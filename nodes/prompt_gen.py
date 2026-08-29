"""Prompting: a VLM looks at the actual image and writes the motion prompt.

Calls any OpenAI-compatible endpoint (vLLM serving Qwen2.5-VL, llama.cpp,
or a cloud API). If the endpoint is down, falls back to a solid template
prompt so the pipeline never blocks on the LLM layer.

Style encoded here = "fluidity" I2V rules:
- motion must be consistent with the frozen pose (no pose teleporting)
- lean on ambient physics: smoke, steam, hair, fabric, background life
- one slow camera move
- explicit smoothness vocabulary (the interpolation pass does the rest)
"""
import base64
import json
import re

from openai import OpenAI

from config import settings
from state import PipelineState

SYSTEM = """You write prompts for an image-to-video diffusion model (Wan 2.2).
You will be shown the exact start frame. Reply with STRICT JSON only:

{"caption": "...", "motion_prompt": "...", "negative_prompt": "..."}

Rules for motion_prompt (60-110 words):
- Describe the subject as seen, then 2-4 motions physically consistent with
  the current pose. Never make the subject stand, turn around, or teleport.
- Prefer ambient physics: smoke curling, steam rising, hair/fabric moving,
  soft background activity, light shifting.
- Exactly one slow camera move (push-in, orbit, or drift).
- End with smoothness vocabulary: "smooth fluid motion, cinematic, high
  detail, stable face".
Rules for negative_prompt: face distortion, morphing, warped hands, extra
fingers, flicker, jitter, static image — plus anything specific to this image
that could melt."""

ACTION_SYSTEM = """You write prompts for an image-to-video diffusion model (Wan 2.2).
You will be shown the exact start frame. Reply with STRICT JSON only:

{"caption": "...", "motion_prompt": "...", "negative_prompt": "..."}

This is an ACTION shot: the subject must perform the requested action. Rules
for motion_prompt (60-110 words):
- Describe the subject as seen, then the requested action as ONE continuous,
  physically plausible movement (weight shifts, limbs move naturally through
  space). The subject's identity, colors and design must stay EXACTLY the same
  throughout — only its pose and position change.
- Stage the action across the full clip: begin from the current pose, end in
  the action's final state. No teleporting, no cuts.
- Background stays consistent; ambient life may continue subtly.
- Exactly one slow camera move that serves the action (track, orbit, or zoom).
- End with: "smooth continuous motion, consistent character, cinematic, high
  detail".
Rules for negative_prompt: identity change, different character, morphing into
another object, melted limbs, extra limbs, flicker, teleporting, jump cut —
plus anything specific to this image that could break."""

FALLBACK_PROMPT = (
    "The subject in the frame moves naturally and subtly within their current "
    "pose: a small head turn, a relaxed breath, gentle hand movement. Ambient "
    "elements drift — smoke, steam, or background life. Slow cinematic camera "
    "push-in, shallow depth of field, smooth fluid motion, high detail, stable face."
)
FALLBACK_NEGATIVE = (
    "face distortion, morphing, warped hands, extra fingers, flicker, jitter, "
    "static image, sudden pose change"
)


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json.loads(text)


def prompt_node(state: PipelineState) -> PipelineState:
    log = state.get("log", [])
    plan = state.get("prompt_plan") or {}
    if plan:
        attempt = state.get("attempt", 1)
        adjustment = state.get("qc_adjustment", "")
        if attempt >= 3 and plan.get("collapse"):
            body, rung = plan["collapse"], "collapse"
        elif attempt == 2 and adjustment:
            body, rung = plan["motion"] + " " + adjustment, "motion+judge-correction"
        else:
            body, rung = plan["motion"], "motion"
        return {
            "caption": "(template plan)",
            "motion_prompt": body,
            "negative_prompt": state.get("negative_override") or FALLBACK_NEGATIVE,
            "log": log + [f"prompt: template rung={rung} attempt={attempt}"],
        }
    override = state.get("prompt_override", "")
    if override:
        return {
            "caption": "(user override)",
            "motion_prompt": override,
            "negative_prompt": state.get("negative_override") or FALLBACK_NEGATIVE,
            "log": log + ["prompt: USER OVERRIDE, used verbatim (retries re-roll seed only)"],
        }
    user_extra = state.get("style_hint", "")
    action = state.get("action_hint", "")
    adjustment = state.get("qc_adjustment", "")
    system = ACTION_SYSTEM if action else SYSTEM

    instruction = "Write the JSON for this start frame."
    if action:
        instruction += f" REQUESTED ACTION: {action}"
    if user_extra:
        instruction += f" Creative direction from the user: {user_extra}"
    if adjustment:
        instruction += (
            f" A previous attempt failed QC; apply this correction: {adjustment}"
        )

    try:
        client = OpenAI(base_url=settings.vlm_base_url, api_key=settings.vlm_api_key)
        resp = client.chat.completions.create(
            model=settings.vlm_model,
            temperature=0.4,
            max_tokens=500,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + _b64(state["prepped_image"])
                            },
                        },
                        {"type": "text", "text": instruction},
                    ],
                },
            ],
        )
        data = _parse_json(resp.choices[0].message.content)
        return {
            "caption": data.get("caption", ""),
            "motion_prompt": data["motion_prompt"],
            "negative_prompt": data.get("negative_prompt", FALLBACK_NEGATIVE),
            "log": log + ["prompt: VLM-generated"],
        }
    except Exception as e:  # endpoint down, bad JSON, etc. — degrade, don't die
        prompt = FALLBACK_PROMPT
        if user_extra:
            prompt = f"{user_extra}. {prompt}"
        return {
            "caption": "(VLM unavailable)",
            "motion_prompt": prompt,
            "negative_prompt": FALLBACK_NEGATIVE,
            "log": log + [f"prompt: fallback template ({type(e).__name__}: {e})"],
        }
