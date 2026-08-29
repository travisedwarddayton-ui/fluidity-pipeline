"""Ingest: normalize any source image into a model-ready PNG.

- Handles HEIC (iPhone default) via pillow-heif.
- Applies EXIF orientation.
- Crops to the target aspect. When trimming height, bias the crop upward
  (0.35) so faces in the upper-middle of typical photos survive; when
  trimming width, center.
- Lanczos resize to the exact bucket resolution.
"""
import os
import time
from PIL import Image, ImageOps

from config import BUCKETS, settings
from state import PipelineState

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # HEIC support optional if inputs are already jpg/png
    pass


def _crop_to_aspect(img: Image.Image, tw: int, th: int) -> Image.Image:
    w, h = img.size
    target_ratio = tw / th
    src_ratio = w / h

    if abs(src_ratio - target_ratio) < 1e-3:
        return img

    if src_ratio > target_ratio:
        # source too wide -> trim width, centered
        new_w = int(h * target_ratio)
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))

    # source too tall -> trim height, biased toward the top for faces
    new_h = int(w / target_ratio)
    top = int((h - new_h) * 0.35)
    return img.crop((0, top, w, top + new_h))


def ingest_node(state: PipelineState) -> PipelineState:
    aspect = state.get("aspect", "vertical")
    if aspect not in BUCKETS:
        raise ValueError(f"aspect must be one of {list(BUCKETS)}, got {aspect!r}")
    tw, th = BUCKETS[aspect]

    run_dir = os.path.join(settings.work_dir, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    img = Image.open(state["image_path"])
    img = ImageOps.exif_transpose(img).convert("RGB")

    img = _crop_to_aspect(img, tw, th)
    if img.size != (tw, th):
        img = img.resize((tw, th), Image.LANCZOS)

    out = os.path.join(run_dir, f"input_{tw}x{th}.png")
    img.save(out)

    return {
        "run_dir": run_dir,
        "prepped_image": out,
        "width": tw,
        "height": th,
        "attempt": 1,
        "log": state.get("log", []) + [f"ingest: {state['image_path']} -> {out}"],
    }
