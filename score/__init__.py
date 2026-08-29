"""score — the measurement layer. Nothing else in the refinery can be built
first: until scoring exists there is no bar and no selection."""
from __future__ import annotations
import json
import os

from .axes import AXES, content_id
from .proxies import all_proxies
from .scorecard import VisualScorecard

CACHE = os.environ.get("REFINERY_CACHE", ".score_cache")


def score_file(path: str, targets: dict | None = None, use_cache: bool = True) -> VisualScorecard:
    """Score one image or clip on every available axis.

    Idempotent: keyed on the content hash, so re-scoring the same bytes is a
    cache hit. An axis whose model is unavailable is recorded as UNMEASURED and
    BLOCKS convergence -- it is never silently treated as a pass.
    """
    cid = content_id(path)
    cpath = os.path.join(CACHE, f"{cid}.json")
    if use_cache and os.path.exists(cpath):
        raw = json.load(open(cpath))
    else:
        proxies = all_proxies(path)
        raw = {"axes": {}, "detail": {"proxies": proxies}, "tiers": {}, "unmeasured": []}
        for ax in AXES:
            if not ax.available():
                raw["unmeasured"].append(ax.name)
                continue
            try:
                v, d = ax.score(path, proxies)
            except Exception as e:
                raw["unmeasured"].append(ax.name)
                raw["detail"][ax.name] = {"error": f"{type(e).__name__}: {e}"}
                continue
            raw["axes"][ax.name] = round(float(v), 6)
            raw["detail"][ax.name] = d
            raw["tiers"][ax.name] = ax.tier
        os.makedirs(CACHE, exist_ok=True)
        json.dump(raw, open(cpath, "w"), indent=1)

    sc = VisualScorecard(axes=raw["axes"], detail=raw["detail"],
                         unmeasured=raw["unmeasured"], targets=dict(targets or {}))
    sc.detail["tiers"] = raw.get("tiers", {})

    # deterministic hard flags -- defects veto at any composite
    px = raw["detail"]["proxies"]
    if px["n_frames_sampled"] > 1 and px["motion"]["is_slideshow"]:
        sc.hard_flags.append("slideshow: no subject motion after camera compensation")
    if px["exposure"]["clipped_white"] > 0.05:
        sc.hard_flags.append(f"blown highlights {px['exposure']['clipped_white']:.1%}")
    return sc
