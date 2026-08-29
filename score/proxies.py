"""Deterministic cinematography proxies — no weights, nothing to drift.

These are computed from pixels only, so they are reproducible forever and cost
nothing. They are NOT a substitute for the human-trained axes; they are the
sub-metrics that make a low score explainable instead of a black box.
"""
from __future__ import annotations
import cv2
import numpy as np


def _frames(path: str, n: int = 16):
    """Evenly sample n frames. A still image is a 1-frame video."""
    img = cv2.imread(path)
    if img is not None:
        return [img]
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError(f"no frames in {path}")
    idxs = np.linspace(0, total - 1, min(n, total)).astype(int)
    out, want = [], set(idxs.tolist())
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out.append(f)
        i += 1
    cap.release()
    return out


def stopping_power(first) -> float:
    """How much the opening frame demands a stop. Scroll-stopping is a first-frame
    property: contrast range, edge density and colour punch, before any motion."""
    g = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(g, [2, 98])
    contrast = (hi - lo) / 255.0
    edges = cv2.Canny(g, 60, 160).mean() / 255.0
    sat = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)[:, :, 1].mean() / 255.0
    return float(np.clip(0.45 * contrast + 0.35 * min(edges * 6, 1.0) + 0.20 * sat, 0, 1))


def motion_energy(frames) -> dict:
    """Subject motion, not camera motion. Global flow is removed by subtracting the
    median displacement, so a pan over a still no longer reads as animation."""
    if len(frames) < 2:
        return {"mean": 0.0, "residual": 0.0, "is_slideshow": True}
    mags, res = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        ga = cv2.cvtColor(cv2.resize(a, (320, 180)), cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(cv2.resize(b, (320, 180)), cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        m = np.linalg.norm(fl, axis=2)
        mags.append(float(m.mean()))
        gx, gy = np.median(fl[..., 0]), np.median(fl[..., 1])
        res.append(float(np.linalg.norm(fl - np.array([gx, gy]), axis=2).mean()))
    mean, residual = float(np.mean(mags)), float(np.mean(res))
    return {"mean": round(mean, 4), "residual": round(residual, 4),
            "is_slideshow": residual < 0.15}


def palette(frames) -> dict:
    """Harmony and punch. Wide hue spread with low saturation reads muddy; a tight
    hue cluster at high saturation reads designed."""
    hs = np.concatenate([cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2HSV)
                         .reshape(-1, 3) for f in frames])
    hue = hs[:, 0].astype(np.float32) * (2 * np.pi / 180.0)
    r = float(np.hypot(np.cos(hue).mean(), np.sin(hue).mean()))   # circular concentration
    return {"hue_concentration": round(r, 4),
            "saturation": round(float(hs[:, 1].mean() / 255), 4),
            "value_spread": round(float(hs[:, 2].std() / 255), 4)}


def exposure(frames) -> dict:
    g = np.concatenate([cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).ravel()
                        for f in frames])
    return {"clipped_black": round(float((g < 4).mean()), 4),
            "clipped_white": round(float((g > 251).mean()), 4),
            "dynamic_range": round(float(np.subtract(*np.percentile(g, [98, 2])) / 255), 4)}


def sharpness(frames) -> dict:
    v = [cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for f in frames]
    return {"mean": round(float(np.mean(v)), 1), "min": round(float(np.min(v)), 1),
            "worst_frame": int(np.argmin(v))}


def all_proxies(path: str) -> dict:
    fs = _frames(path)
    return {"stopping_power": round(stopping_power(fs[0]), 4),
            "motion": motion_energy(fs), "palette": palette(fs),
            "exposure": exposure(fs), "sharpness": sharpness(fs),
            "n_frames_sampled": len(fs)}
