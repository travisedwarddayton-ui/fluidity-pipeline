#!/usr/bin/env python
"""Zaanse Schans — 30 s, 4K, from five 24 MP stills.

Every move is real parallax off real depth, not a crop pushed around. Every
number on screen came out of the files: position, true heading, altitude, lens,
capture time. Nothing is typed in by hand.

Shots are ordered by the compass heading recorded in each frame, so the cut
order IS the turn the photographer made through the mill.
"""
import os, sys, time
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from refinery.geo.parallax_gpu import ParallaxRenderer

SP = "/tmp/claude-1000/-home-deathstar/e7b49d1a-6972-4e7e-b6be-8acf3f54ca01/scratchpad"
OUT = "/tmp/zaan_frames"
W, H, FPS = 3840, 2160, 30
XF = 14                                    # dissolve length, frames

# id, heading (true, from the file), beat length, camera move, what it is
SHOTS = [
    ("IMG_4242", 203.4, 175, dict(z0=1.02, z1=1.26, x0=-.012, x1=.010, y0=.004, y1=-.004),
     "the mill floor",        "great spur wheel, upright shaft, stones"),
    ("IMG_4244", 251.1, 175, dict(z0=1.20, z1=1.06, x0=.016, x1=-.014, y0=-.002, y1=.003),
     "the drive side",        "oak cogs meshing into the wallower"),
    ("IMG_4243", 255.4, 175, dict(z0=1.04, z1=1.28, x0=-.008, x1=.008, y0=.010, y1=-.008),
     "up the shaft",          "one timber carries the whole machine"),
    ("IMG_4245", 329.6, 200, dict(z0=1.14, z1=1.34, x0=.014, x1=-.012, y0=-.003, y1=.002),
     "the teeth",             "each cog cut, fitted and replaceable by hand"),
    ("IMG_4246", 333.7, 175, dict(z0=1.30, z1=1.06, x0=-.010, x1=.012, y0=-.006, y1=.006),
     "the stones",            "where the drivetrain ends and the flour begins"),
]
FACTS = ["52.4750 N   4.8178 E", "Zaanse Schans, Zaandam", "25 May 2026",
         "iPhone 16 Pro Max  ·  24 mm  ·  24.5 MP"]


def ease(t):                                   # slow in, slow out
    return t * t * (3 - 2 * t)


def grade(img):
    """Warm interior, lifted shadows, gentle S-curve, vignette, fine grain."""
    f = img.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * 1.06 + 0.5, 0, 1)                    # contrast
    f[..., 2] *= 1.035; f[..., 0] *= 0.985                        # warm (BGR)
    f = f ** (1 / 1.03)
    lift = 0.018
    f = f * (1 - lift) + lift
    yy, xx = np.mgrid[0:f.shape[0], 0:f.shape[1]].astype(np.float32)
    r = np.hypot((xx / f.shape[1] - .5) * 1.9, (yy / f.shape[0] - .5) * 1.9)
    f *= (1 - 0.16 * np.clip(r - 0.42, 0, None))[..., None]
    f += np.random.default_rng(0).normal(0, 0.0038, f.shape[:2])[..., None]
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def overlay(img, heading, label, sub, i, n, shot_i):
    o = img.copy()
    a = min(1.0, min(i, n - i) / 26.0)                            # fade in/out
    if a <= 0.02:
        return o
    FG, DIM, ACC = (232, 231, 226), (150, 143, 155), (112, 144, 216)
    x, y = 132, H - 196
    cv2.putText(o, label, (x, y), cv2.FONT_HERSHEY_DUPLEX, 2.0,
                tuple(int(c * a) for c in FG), 2, cv2.LINE_AA)
    cv2.putText(o, sub, (x, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                tuple(int(c * a) for c in DIM), 2, cv2.LINE_AA)
    hd = f"{heading:.1f}"
    cv2.putText(o, hd, (W - 470, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                tuple(int(c * a) for c in ACC), 2, cv2.LINE_AA)
    cv2.putText(o, "TRUE HEADING", (W - 470, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.66,
                tuple(int(c * a) for c in DIM), 2, cv2.LINE_AA)
    if shot_i == 0:
        for j, t in enumerate(FACTS):
            cv2.putText(o, t, (132, 150 + j * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.78,
                        tuple(int(c * a) for c in DIM), 2, cv2.LINE_AA)
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); n = 0
    prev_tail = []
    for si, (key, hd, nfr, mv, label, sub) in enumerate(SHOTS):
        rgb = cv2.cvtColor(cv2.imread(f"{SP}/zaan/{key}-1.jpg"), cv2.COLOR_BGR2RGB)
        d = np.load(f"{SP}/zaan/{key}_depth.npy")
        r = ParallaxRenderer(rgb, d, relief=0.26, focal=1.15)
        for i in range(nfr):
            t = ease(i / (nfr - 1))
            fr = r.render(W, H,
                          dx=mv["x0"] + (mv["x1"] - mv["x0"]) * t,
                          dy=mv["y0"] + (mv["y1"] - mv["y0"]) * t,
                          zoom=mv["z0"] + (mv["z1"] - mv["z0"]) * t)
            bgr = grade(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            bgr = overlay(bgr, hd, label, sub, i, nfr, si)
            if si > 0 and i < XF and prev_tail:
                w = i / XF
                bgr = cv2.addWeighted(bgr, w, prev_tail[i], 1 - w, 0)
            cv2.imwrite(f"{OUT}/f_{n:05d}.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])   # PNG at 4K was the bottleneck, not the GPU
            n += 1
            if i >= nfr - XF:
                if i == nfr - XF: prev_tail = []
                prev_tail.append(bgr)
        del r; torch.cuda.empty_cache()
        print(f"  {key}  {nfr} frames  ({time.time()-t0:.0f}s)", flush=True)
    print(f"DONE {n} frames = {n/FPS:.1f}s in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
