"""python -m score.cli <file|dir> [--corpus corpus.json] [--build-corpus DIR]"""
from __future__ import annotations
import argparse
import glob
import json
import os

from . import score_file
from .corpus import build, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", default="")
    ap.add_argument("--build-corpus", default="")
    ap.add_argument("--out", default="corpus.json")
    ap.add_argument("--percentile", type=float, default=75.0)
    ap.add_argument("--corpus", default="")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON on stdout (the service contract)")
    a = ap.parse_args()

    if a.build_corpus:
        spec = build(a.build_corpus, a.out, a.percentile)
        print(f"corpus: {spec['n']} items -> {a.out}")
        for ax, p in spec["percentiles"].items():
            print(f"  {ax:14s} p25={p['p25']:.3f} p50={p['p50']:.3f} "
                  f"p75={p['p75']:.3f} p90={p['p90']:.3f}")
        print(f"\ntargets @P{int(a.percentile)}: " +
              "  ".join(f"{k}={v:.3f}" for k, v in spec["targets"].items()))
        return

    spec = json.load(open(a.corpus)) if a.corpus else None
    targets = spec["targets"] if spec else {}
    paths = ([a.target] if os.path.isfile(a.target)
             else sorted(p for e in ("mp4", "mov", "MOV", "jpg", "png")
                         for p in glob.glob(os.path.join(a.target, f"*.{e}"))))
    if a.json:
        out = []
        for p in paths:
            sc = score_file(p, targets)
            row = {"path": p, "axes": sc.axes, "composite": sc.composite,
                   "hard_flags": sc.hard_flags, "unmeasured": sc.unmeasured,
                   "deficiencies": sc.deficiencies, "detail": sc.detail}
            if spec:
                row["pct"] = rank(sc, spec)
            out.append(row)
        print(json.dumps(out))
        return

    for p in paths:
        sc = score_file(p, targets)
        line = f"{os.path.basename(p):34s} {sc.line()}"
        if spec:
            pc = rank(sc, spec)
            line += "  pct=" + ",".join(f"{k[:4]}:{v:.0f}" for k, v in sorted(pc.items()))
        print(line)
        if sc.deficiencies:
            print(f"{'':34s} BLOCKED: " + "; ".join(sc.deficiencies))


if __name__ == "__main__":
    main()
