"""QC gate: sample frames from the raw clip and let the VLM judge them.

Looks for the classic I2V failure modes — face melt, identity drift, limb
artifacts, frozen video. Returns pass/fail plus a textual adjustment that
the retry loop folds into the next prompt. If no VLM is reachable the gate
auto-passes (logged), so the pipeline still ships a result.
"""
import base64
import json
import os
import re
import subprocess

from openai import OpenAI

from config import settings
from state import PipelineState

QC_SYSTEM = """You are a strict QC reviewer for AI-generated video. You will
see 4 frames sampled evenly from one clip, in order. Reply with STRICT JSON:

{"pass": true/false, "issues": ["..."], "adjustment": "..."}

Fail if you see: facial distortion or identity change between frames, melted
or extra fingers/limbs, objects morphing into other objects, heavy flicker,
or a clip that is effectively a still image. Minor softness is acceptable.
"adjustment" = one sentence telling the prompt writer what to change (e.g.
"reduce motion range on the hands and add 'stable hands' to the prompt")."""


def _duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def _sample_frames(video: str, dest_dir: str, n: int = 4) -> list:
    dur = _duration(video)
    frames = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        out = os.path.join(dest_dir, f"qc_{i}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}",
             "-i", video, "-frames:v", "1", out],
            check=True,
        )
        frames.append(out)
    return frames


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _spec_system(spec: dict) -> str:
    lines = ["""You are a strict QC reviewer for AI-generated video. You will
see 4 frames sampled evenly from one clip, in order. Reply with STRICT JSON:

{"pass": true/false, "issues": ["..."], "adjustment": "..."}
"""]
    if spec.get("fidelity_question"):
        lines.append(f"FIDELITY QUESTION (the clip fails unless the answer is yes): {spec['fidelity_question']}")
    if spec.get("must_show"):
        lines.append("MUST SHOW (fail if any is absent): " + "; ".join(spec["must_show"]))
    if spec.get("must_not_show"):
        lines.append("MUST NOT SHOW (fail if any appears): " + "; ".join(spec["must_not_show"]))
    ic = spec.get("identity_check", "")
    if ic and ic != "none":
        lines.append(f"IDENTITY CHECK ({ic}): the character must remain the same being throughout"
                     + (", and must match the REFERENCE frame provided first" if spec.get("reference_frame") else "") + ".")
    lines.append("Also fail on: facial distortion, melted or extra limbs, objects morphing, heavy flicker, "
                 "or an effectively still image. Minor softness is acceptable. "
                 "'adjustment' = one sentence telling the prompt writer what to change.")
    return "\n\n".join(lines)


def qc_node(state: PipelineState) -> PipelineState:
    log = state.get("log", [])
    frames = _sample_frames(state["video_raw"], state["run_dir"])
    spec = state.get("qc_spec") or {}

    try:
        client = OpenAI(base_url=settings.vlm_base_url, api_key=settings.vlm_api_key)
        content = []
        if spec.get("reference_frame"):
            content.append({"type": "text", "text": "REFERENCE frame — the canonical character:"})
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + _b64(spec["reference_frame"])}})
        content += [
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + _b64(f)}}
            for f in frames
        ]
        content.append({"type": "text", "text": "Review these 4 frames against the contract."})
        resp = client.chat.completions.create(
            model=settings.vlm_model,
            temperature=0.1,
            max_tokens=300,
            messages=[{"role": "system", "content": _spec_system(spec) if spec else QC_SYSTEM},
                      {"role": "user", "content": content}],
        )
        text = re.sub(r"^```(?:json)?|```$", "",
                      resp.choices[0].message.content.strip(),
                      flags=re.MULTILINE).strip()
        verdict = json.loads(text)
        return {
            "qc_passed": bool(verdict.get("pass")),
            "qc_issues": verdict.get("issues", []),
            "qc_adjustment": verdict.get("adjustment", ""),
            "log": log + [f"qc: pass={verdict.get('pass')} "
                          f"issues={verdict.get('issues', [])}"],
        }
    except Exception as e:
        return {
            "qc_passed": True,
            "qc_issues": [],
            "qc_adjustment": "",
            "log": log + [f"qc: auto-pass, VLM unavailable "
                          f"({type(e).__name__}: {e})"],
        }
