"""DOVER — the real technical and aesthetic axes.

One forward pass yields two disentangled scores from two separate backbones:
a Technical Quality Evaluator (distortion, compression, blur) and an Aesthetic
Quality Evaluator (composition, content preference). Reported SRCC against human
MOS is 0.88-0.91 on KoNViD-1k / LSVQ / YouTube-UGC.

Known limitation, stated rather than hidden: DOVER is trained on USER-GENERATED
video, not AI-generated video. Distribution mismatch is real. It is still a far
better ruler than our proxies, and because the corpus is scored with the same
code the percentile comparison stays valid either way.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DOVER_DIR = os.path.join(os.path.dirname(HERE), "vendor", "DOVER")
WEIGHTS = os.path.join(DOVER_DIR, "pretrained_weights", "DOVER.pth")

# DOVER's published constants, copied from fuse_results() in evaluate_one_video.py.
# NOTE the asymmetry: technical SUBTRACTS its offset, aesthetic ADDS its own, and
# the branches fuse 0.6104 / 0.3896 -- not 0.5/0.5. Getting either wrong silently
# produces plausible-looking numbers, which is the worst kind of bug.
_T_OFF, _T_STD, _T_W = 0.1107, 0.07355, 0.6104
_A_OFF, _A_STD, _A_W = -0.08285, 0.03774, 0.3896        # z = (raw + 0.08285)/std


def available() -> bool:
    return os.path.exists(WEIGHTS)


_MODEL = None
_OPT = None
_DEV = None


def _load(device: str):
    global _MODEL, _OPT, _DEV
    if _MODEL is not None and _DEV == device:
        return _MODEL, _OPT
    _DEV = device
    if DOVER_DIR not in sys.path:
        sys.path.insert(0, DOVER_DIR)
    from dover.models import DOVER
    opt = yaml.safe_load(open(os.path.join(DOVER_DIR, "dover.yml")))["data"]["val-l1080p"]["args"]
    m = DOVER(**yaml.safe_load(open(os.path.join(DOVER_DIR, "dover.yml")))["model"]["args"]).to(device)
    m.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    m.eval()
    _MODEL, _OPT = m, opt
    return _MODEL, _OPT


def _views(path: str, opt: dict, device: str):
    """Build DOVER's two decomposed views from the clip."""
    sys.path.insert(0, DOVER_DIR) if DOVER_DIR not in sys.path else None
    from dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition
    samplers = {}
    for k, o in opt["sample_types"].items():          # DOVER's own branch, verbatim
        if "t_frag" not in o:
            samplers[k] = UnifiedFrameSampler(o["clip_len"], o["num_clips"], o["frame_interval"])
        else:
            samplers[k] = UnifiedFrameSampler(
                o["clip_len"] // o["t_frag"], o["t_frag"], o["frame_interval"], o["num_clips"])
    views, _ = spatial_temporal_view_decomposition(path, opt["sample_types"], samplers)
    mean = torch.FloatTensor([123.675, 116.28, 103.53])
    std = torch.FloatTensor([58.395, 57.12, 57.375])
    out = {}
    for k, v in views.items():
        v = ((v.permute(1, 2, 3, 0) - mean) / std).permute(3, 0, 1, 2)
        n = opt["sample_types"][k].get("num_clips", 1)
        out[k] = v.reshape(v.shape[0], n, -1, *v.shape[2:]).transpose(0, 1).to(device)
    return out


def _as_clip(path: str) -> tuple[str, bool]:
    """DOVER reads video. A still is turned into a 1s clip so the SAME ruler
    measures both -- a corpus that mixes media must not switch rulers mid-way."""
    import subprocess, tempfile
    if path.lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".avi")):
        return path, False
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", path,
                    "-t", "1", "-r", "24", "-c:v", "libx264", "-crf", "12",
                    "-pix_fmt", "yuv420p", "-vf",
                    "scale=trunc(iw/2)*2:trunc(ih/2)*2", tmp], check=True)
    return tmp, True


def score(path: str, device: str = "cpu") -> dict:
    """Try the requested device, fall back to CPU on OOM.

    A fixed free-VRAM threshold cannot know how big THIS clip's views will be,
    so guessing is the wrong control. Attempt, catch the OOM, retry on CPU, and
    record which device actually produced the number. Slower beats unmeasured --
    and unmeasured would block the whole run.
    """
    try:
        return _score(path, device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        r = _score(path, "cpu")
        r["fallback"] = "cuda_oom"
        return r


def _score(path: str, device: str = "cpu") -> dict:
    m, opt = _load(device)
    path, tmp = _as_clip(path)
    try:
        v = _views(path, opt, device)
    finally:
        pass
    with torch.no_grad():
        raw = [r.mean().item() for r in m(v)]
    if tmp:
        os.unlink(path)
    tech, aes = raw[0], raw[1]
    zt = (tech - _T_OFF) / _T_STD
    za = (aes - _A_OFF) / _A_STD
    sig = lambda z: float(1 / (1 + np.exp(-z)))
    return {"technical": sig(zt), "aesthetic": sig(za),
            "raw_technical": round(tech, 5), "raw_aesthetic": round(aes, 5),
            "z_technical": round(float(zt), 3), "z_aesthetic": round(float(za), 3),
            "overall": sig(_T_W * zt + _A_W * za),      # DOVER's own fused score
            "device": device}
