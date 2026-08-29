"""C1-C3: fan out N candidates, score every one, select the best.

The one-card reality: Wan wants the whole GPU, so the fan-out is over the
CANDIDATE SET and execution is serial. `Send`-style concurrency becomes real
only on a second card; the topology does not change, the scheduler does.

Idempotent: a candidate whose file already exists is not regenerated, so an
interrupted sweep resumes. Scoring is content-hash cached on top of that.
"""
from __future__ import annotations
import json
import os
import pathlib
import random
import sys
import time
from typing import TypedDict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from langgraph.graph import END, START, StateGraph

from graph import app as clip_graph

# Generation and scoring are separate services with incompatible runtimes: the
# clip graph is py3.10 + ComfyUI client, the scorers are py3.12 + torch. They
# talk over a JSON contract on a subprocess boundary rather than sharing an
# interpreter -- the same pattern factory.py already uses for FLUX keyframes.
SCORER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      ".venv-score", "bin", "python")


class FanState(TypedDict, total=False):
    image_path: str
    aspect: str
    prompt: str
    negative: str
    n: int
    out_dir: str
    corpus: dict
    corpus_path: str
    seeds: list
    candidates: list          # [{seed, path, axes, composite, pct, flags}]
    selected: dict
    log: list


def plan(s: FanState) -> dict:
    rng = random.Random(1337)                       # deterministic sweep -> reproducible
    seeds = [rng.randint(1, 2**31 - 1) for _ in range(s.get("n", 4))]
    os.makedirs(s["out_dir"], exist_ok=True)
    return {"seeds": seeds, "log": [f"plan: {len(seeds)} candidates, seeds={seeds}"]}


def generate_serial(s: FanState) -> dict:
    out, log = [], list(s.get("log", []))
    for i, seed in enumerate(s["seeds"]):
        dest = os.path.join(s["out_dir"], f"cand_{i}_{seed}.mp4")
        if os.path.exists(dest):
            log.append(f"cand {i}: exists, skip (idempotent)")
        else:
            t0 = time.time()
            st = clip_graph.invoke({
                "image_path": s["image_path"],
                "aspect": s["aspect"],
                "prompt_override": s["prompt"],
                "negative_override": s["negative"],
                "seed": seed,
                "overrides": {},
            })
            v = st.get("video_final") or st.get("video_raw")
            if not v:
                log.append(f"cand {i}: FAILED, no video")
                continue
            os.replace(v, dest)
            log.append(f"cand {i}: {time.time()-t0:.0f}s -> {os.path.basename(dest)}")
        out.append({"seed": seed, "path": dest})
        print(log[-1], flush=True)
    return {"candidates": out, "log": log}


def score_all(s: FanState) -> dict:
    import subprocess
    cmd = [SCORER, "-m", "score.cli", s["out_dir"], "--json"]
    if s.get("corpus_path"):
        cmd += ["--corpus", s["corpus_path"]]
    # no forced device: score.axes.device() picks the GPU when it has room and
    # falls back when ComfyUI or vLLM is holding it. Forcing cuda into a full
    # card makes the axis UNMEASURED, which correctly blocks -- but wastes a run.
    env = dict(os.environ)
    r = subprocess.run(cmd, capture_output=True, text=True,
                       cwd=os.path.dirname(SCORER.rsplit("/.venv-score", 1)[0]) or ".",
                       env=env)
    if r.returncode != 0:
        raise RuntimeError(f"scorer failed rc={r.returncode}: {r.stderr[-1500:]}")
    rows = {os.path.abspath(x["path"]): x for x in json.loads(r.stdout.strip().splitlines()[-1])}
    scored = []
    for c in s["candidates"]:
        x = rows.get(os.path.abspath(c["path"]))
        if not x:
            print(f"  score {os.path.basename(c['path'])}: NOT SCORED", flush=True)
            continue
        row = dict(c, axes=x["axes"], composite=x["composite"],
                   flags=x["hard_flags"], deficiencies=x["deficiencies"],
                   pct=x.get("pct", {}))
        scored.append(row)
        ax = "  ".join(f"{k}={v:.3f}" for k, v in sorted(x["axes"].items()))
        print(f"  score {os.path.basename(c['path'])}: composite={x['composite']:.4f}  {ax}"
              f"  hard={len(x['hard_flags'])}", flush=True)
    return {"candidates": scored}


def select(s: FanState) -> dict:
    """Defects veto first, then composite. A beautiful broken clip never wins."""
    ok = [c for c in s["candidates"] if not c["flags"]] or s["candidates"]
    best = max(ok, key=lambda c: c["composite"])
    spread = ([round(c["composite"], 4) for c in s["candidates"]])
    return {"selected": best,
            "log": s["log"] + [f"select: {os.path.basename(best['path'])} "
                               f"composite={best['composite']} from spread {spread}"]}


def build():
    g = StateGraph(FanState)
    g.add_node("plan", plan)
    g.add_node("generate", generate_serial)
    g.add_node("score", score_all)
    g.add_node("select", select)
    g.add_edge(START, "plan"); g.add_edge("plan", "generate")
    g.add_edge("generate", "score"); g.add_edge("score", "select")
    g.add_edge("select", END)
    return g.compile()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="static, still image, frozen, morphing, "
                    "melted hands, extra limbs, warped face, flicker, watermark, text")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--aspect", default="landscape_draft")
    ap.add_argument("--out", default="runs/fanout")
    ap.add_argument("--corpus", default="")
    a = ap.parse_args()
    st = build().invoke({"image_path": a.image, "aspect": a.aspect, "prompt": a.prompt,
                         "negative": a.negative, "n": a.n, "out_dir": a.out,
                         "corpus_path": os.path.abspath(a.corpus) if a.corpus else ""},
                        {"recursion_limit": 50})
    print("\n=== RESULT ===")
    for c in st["candidates"]:
        mark = "  <-- SELECTED" if c["path"] == st["selected"]["path"] else ""
        print(f"{os.path.basename(c['path']):28s} composite={c['composite']:.4f} "
              f"{c.get('pct','')}{mark}")
    json.dump(st["candidates"], open(os.path.join(a.out, "candidates.json"), "w"), indent=1)
