"""The single state object that flows through the graph.

total=False because nodes progressively populate it; LangGraph merges the
partial dicts each node returns.
"""
from typing import TypedDict, List


class PipelineState(TypedDict, total=False):
    # -- inputs --------------------------------------------------------
    image_path: str          # original upload (HEIC/JPG/PNG/anything PIL reads)
    aspect: str              # "vertical" | "landscape" (+ "_draft" variants)
    style_hint: str          # optional extra direction from the CLI
    action_hint: str         # optional character ACTION — switches prompt rules
    prompt_override: str     # exact positive prompt — bypasses VLM authorship
    negative_override: str   # exact negative prompt (used with prompt_override)
    prompt_plan: dict        # v3 templates: {"motion": str, "collapse": str} — rung by attempt
    attempt_overrides: dict  # v3 templates: {"2": {node.input: val}, "3": {...}} sampler jitter
    qc_spec: dict            # v3 templates: per-beat judge contract (+ optional reference_frame)
    end_image: str           # first/last conditioning: path to the end frame
    workflow_json: str       # per-beat workflow override (e.g. FLF2V instead of TI2V)
    overrides: dict          # raw node.input overrides passed via --set

    # -- ingest --------------------------------------------------------
    run_dir: str             # per-run working directory
    prepped_image: str       # cropped/resized PNG fed to the model
    width: int
    height: int

    # -- prompting -----------------------------------------------------
    caption: str             # VLM's description of the source image
    motion_prompt: str       # positive prompt sent to the video model
    negative_prompt: str

    # -- generation ----------------------------------------------------
    seed: int
    attempt: int
    video_raw: str           # path to the raw 24fps clip from ComfyUI

    # -- qc ------------------------------------------------------------
    qc_passed: bool
    qc_issues: List[str]
    qc_adjustment: str       # textual fix folded into the next attempt

    # -- post ----------------------------------------------------------
    video_final: str         # interpolated / muxed deliverable

    # -- bookkeeping ----------------------------------------------------
    log: List[str]
