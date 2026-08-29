"""The corpus turns taste you cannot write down into a target you can measure.

You do not describe what 'good' means. You point at work you wish you had made,
and the percentiles of that set become the accept bar. Change the corpus, change
the goal -- with zero code changes. That is what stops the factory overfitting
to one look, and it is the only honest way to say 'exceeds the competition'.
"""
from __future__ import annotations
import glob
import json
import os

import numpy as np

from . import score_file

MIN_CORPUS = 12          # below this, percentiles are noise
MEDIA = ("*.mp4", "*.mov", "*.MOV", "*.jpg", "*.jpeg", "*.png", "*.webp")


def build(corpus_dir: str, out: str = "", percentile: float = 75.0) -> dict:
    paths = sorted(p for pat in MEDIA for p in glob.glob(os.path.join(corpus_dir, pat)))
    if len(paths) < MIN_CORPUS:
        raise ValueError(
            f"corpus has {len(paths)} items, need >= {MIN_CORPUS}. "
            "Refusing to derive a bar from noise -- there would be no honest way "
            "to claim the output exceeds anything.")
    rows, per_axis = [], {}
    for p in paths:
        sc = score_file(p)
        rows.append({"path": p, "axes": sc.axes, "composite": sc.composite})
        for a, v in sc.axes.items():
            per_axis.setdefault(a, []).append(v)

    pcts = {a: {f"p{int(q)}": round(float(np.percentile(v, q)), 6)
                for q in (25, 50, 75, 90)} for a, v in per_axis.items()}
    spec = {"corpus_dir": corpus_dir, "n": len(paths), "percentile": percentile,
            "percentiles": pcts,
            "targets": {a: pcts[a][f"p{int(percentile)}"] for a in pcts},
            "members": rows}
    if out:
        json.dump(spec, open(out, "w"), indent=1)
    return spec


def rank(sc, spec: dict) -> dict:
    """Where does this land in the corpus, per axis? This is the number that
    answers 'does it exceed', and it is a rank, never an invented threshold."""
    out = {}
    for a, v in sc.axes.items():
        vals = [m["axes"][a] for m in spec["members"] if a in m["axes"]]
        out[a] = round(100.0 * float(np.mean([v > x for x in vals])), 1)
    return out
