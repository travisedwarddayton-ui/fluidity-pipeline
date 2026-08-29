"""The twelve manufacturing stages.

STATUS is declared per stage and is not decoration -- a LIVE stage runs today,
a CONTRACT stage raises NotImplementedError with its interface fixed. Contracts
plus gates are a real deliverable; a contract dressed up as a working stage is
green theater, so the distinction is in the code, not a comment.
"""
from __future__ import annotations
import json
import math
import os
import subprocess

from .kernel import Stage, Verdict

LIVE, CONTRACT = "live", "contract"


def _todo(name):
    def f(*a, **k):
        raise NotImplementedError(f"{name}: contract fixed, body not built")
    return f


# ═══════════════════════════════════════════════ PHASE GEO — put the photo in the world

def g1_generate(s):
    """LIVE. Everything the file will tell us about where the camera stood.
    Heading is deliberately absent: this file has no compass track, so yaw is
    declared UNKNOWN here and solved in G3 rather than guessed."""
    src = s["source"]
    out = subprocess.run(["exiftool", "-json", "-GPSLatitude#", "-GPSLongitude#",
                          "-GPSAltitude#", "-LocationAccuracyHorizontal",
                          "-CameraFocalLength35mmEquivalent", "-ImageWidth", "-ImageHeight",
                          src], capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)[0]
    w = d.get("ImageWidth", 1920); h = d.get("ImageHeight", 1080)
    eq35 = float(d.get("CameraFocalLength35mmEquivalent", 24))
    hfov = 2 * math.degrees(math.atan(36.0 / (2 * eq35)))
    fx = (w / 2) / math.tan(math.radians(hfov / 2))
    pose = {"lat": d.get("GPSLatitude"), "lon": d.get("GPSLongitude"),
            "alt": d.get("GPSAltitude"), "h_accuracy_m": d.get("LocationAccuracyHorizontal"),
            "fx": fx, "fy": fx, "cx": w / 2, "cy": h / 2, "hfov_deg": hfov,
            "yaw": None, "solved": False}
    return {"pose_prior": pose}


def g1_gate(s):
    p = s["pose_prior"]
    block = []
    if p.get("lat") is None or p.get("lon") is None:
        block.append("no GPS in the file: nothing to register against")
    if (p.get("h_accuracy_m") or 999) > 50:
        block.append(f"horizontal accuracy {p.get('h_accuracy_m')}m too loose to seed a solve")
    return Verdict(ok=not block, score=1.0 if not block else 0.0, blocking=block)


def g2_generate(s):
    """LIVE. OSM footprints around the prior, and the subject building picked out.
    Deliberately not a Cesium call: the mesh needs a token, the geometry does not,
    so the solve can be proven for free and the mesh upgrades it later."""
    from . import world
    p = s["pose_prior"]
    d = world.fetch(p["lat"], p["lon"], 200)
    subj = world.resolve_subject(d)
    if subj is None:
        return {"world_bbox": [], "tiles_cached": "", "tileset_url": ""}
    b = subj["geom"].bounds
    return {"tileset_url": "osm://overpass", "tiles_cached": world.CACHE,
            "world_bbox": list(b), "subject_tags": subj["tags"],
            "subject_outer": subj.get("outer") or [list(subj["geom"].exterior.coords)]}


def g2_gate(s):
    ok = bool(s.get("world_bbox"))
    t = s.get("subject_tags", {})
    block = [] if ok else ["no building footprint found around the pose prior"]
    if ok and "height" not in t:
        block.append("subject has no height tag: G4 would have no metric anchor")
    return Verdict(ok=not block, score=1.0 if not block else 0.0, blocking=block)


def g3_generate(s):
    """LIVE. Solve heading against the footprint. Reports the FULL hypothesis set,
    because the spread across hypotheses is the honest uncertainty -- a single
    best answer would hide that a flat plane cannot pin yaw."""
    import numpy as np
    from . import solve as S
    p = s["pose_prior"]
    subj = {"tags": s["subject_tags"], "poly": S.subject_poly(s["subject_outer"])}
    best, rows = S.solve(p["lat"], p["lon"], subj,
                         hfov_deg=p["hfov_deg"], pitch_deg=s.get("pitch_deg", 34.6),
                         h_accuracy_m=p.get("h_accuracy_m", 14.0),
                         height_m=float(subj["tags"].get("height", 60)))
    if best is None:
        return {"pose": dict(p), "match_report": {"error": "no viable hypothesis"}}
    top = [r for r in rows if r["score"] > 0.5 * best["score"]]
    ya = np.array([r["yaw"] for r in top]); da = np.array([r["dist"] for r in top])
    fb = set(round(r["edge_bearing"], 1) for r in top)
    pose = dict(p)
    pose.update(yaw=float(ya.mean()), yaw_sigma=float(ya.std()),
                dist_m=float(da.mean()), dist_sigma=float(da.std()),
                facade_bearing=best["edge_bearing"], solved=True)
    return {"pose": pose, "pose_candidates": top[:50],
            "match_report": {"n_hypotheses": len(rows), "n_top": len(top),
                             "facades_in_top": sorted(fb),
                             "facade_unanimous": len(fb) == 1}}


def g3_gate(s):
    """The gate is the AGREEMENT of the hypothesis set, not a self-assessment."""
    m, p = s.get("match_report", {}), s.get("pose", {})
    block, find = [], []
    if not p.get("solved"):
        block.append("no pose solved")
    elif not m.get("facade_unanimous"):
        block.append(f"hypotheses disagree on which facade: {m.get('facades_in_top')}")
    if p.get("yaw_sigma", 999) > 10.0:
        find.append(f"yaw sigma {p.get('yaw_sigma'):.1f} deg exceeds 10 deg: a flat "
                    f"footprint cannot pin heading; needs a photogrammetric mesh")
    score = 1.0 / (1.0 + p.get("yaw_sigma", 999) / 10.0) if p.get("solved") else 0.0
    return Verdict(ok=not block, score=score, findings=find, blocking=block)


def g4_generate(s):
    """LIVE. The ruler. Standoff plus focal length in pixels gives metres per pixel
    at the facade plane, which retro-calibrates every earlier measurement."""
    p = s["pose"]
    d, fx = p["dist_m"], p["fx"]
    mpp = d / fx
    return {"metres_per_px": mpp,
            "scale_evidence": {"standoff_m": d, "standoff_sigma_m": p.get("dist_sigma"),
                               "fx_px": fx, "mm_per_px": mpp * 1000,
                               "frame_covers_m": [1920 * mpp, 1080 * mpp],
                               "subject_height_m": float(s.get("subject_tags", {}).get("height", 0))}}


def g4_gate(s):
    e = s["scale_evidence"]
    block, find = [], []
    if not (0.001 < s["metres_per_px"] < 0.5):
        block.append(f"implausible scale {s['metres_per_px']:.4f} m/px")
    rel = (e.get("standoff_sigma_m") or 0) / max(e["standoff_m"], 1e-6)
    if rel > 0.25:
        find.append(f"standoff uncertain to {rel:.0%}; scale inherits that error")
    return Verdict(ok=not block, score=max(0.0, 1.0 - rel), findings=find, blocking=block)


# ─────────────────────────────────────────────────────────────────────────────
G2_DOC = """CONTRACT. Resolve and cache the Cesium 3D Tiles covering the pose prior.

in : pose_prior.lat/lon, radius_m
out: tileset_url, tiles_cached (content-addressed), world_bbox
gate: tiles actually cover the prior + accuracy radius, and the local tileset is
      non-degenerate (a terrain-only tile where photorealistic mesh was expected
      means the city is not covered and G3 cannot possibly solve).
notes: Google Photorealistic 3D Tiles via Cesium ion. Metered per root-tile
      request, so caching is not an optimisation here -- it is a cost control.
"""

G3_DOC = """CONTRACT (matcher is LIVE). Solve 6-DoF camera pose against the mesh.

This is the load-bearing stage and the reason the pipeline is a graph.

generate: sample N candidate poses over the prior's uncertainty -- position
          within h_accuracy_m, yaw over 360 deg, pitch from the vertical
          vanishing point +/- tolerance. Render each from the Cesium tileset.
evaluate: match each render against the photograph (SIFT + ratio test + RANSAC
          homography). The GATE IS THE INLIER COUNT -- it is self-verifying, so
          a wrong pose cannot pass by asserting itself.
refine  : resample tightly around the best candidate, halving the search radius.
          Budget 3. Escalate with the best pose and its inlier count.

in : pose_prior, tiles_cached, source
out: pose (yaw/pitch/roll solved), pose_candidates, match_report
gate: inliers >= 40 AND median reprojection error <= 6 px
"""

G4_DOC = """CONTRACT. Derive metric scale -- the ruler the footage never had.

Given a solved pose and a mesh at true scale, metres-per-pixel follows from the
depth of the facade along the optical axis and the focal length in pixels.

in : pose, tiles_cached
out: metres_per_px, scale_evidence
gate: an INDEPENDENT check. Reproject a known mesh dimension into the image and
      compare against the same dimension measured from the photo. Agreement
      within 5 percent or the scale is not trusted. Without this the number is
      just a plausible float, which is worse than no number.
effect: every earlier measurement becomes metric -- the 164 px bay period, the
      relief-shell depths, statue heights.
"""

S1_DOC = """CONTRACT. Facts, each with provenance and a position.

in : pose, world_bbox
out: facts[] -- {text, lat, lon, source_uri, retrieved_at, feature_id}
gate: FAIL CLOSED. A fact with no source_uri is DROPPED, never kept and never
      guessed at. A fact whose position falls outside world_bbox is dropped.
      The count of surviving facts is the score.
why : this is the stage that hallucinates if left ungated. The LLM composes
      language around retrieved facts; it never supplies the facts.
"""

S2_DOC = """CONTRACT. Beats as a linked list, each conditioned on the previous.

in : facts, pose, metres_per_px
out: beats[] -- each carries a DATA_MOTION contract naming what moves
gate: every beat's data_motion must name a subject that moves. A beat whose
      motion is only the camera is REJECTED at plan time, before a frame is
      rendered -- the same rule the slideshow veto applies after the fact, moved
      upstream where it costs nothing.
"""

R1_DOC = """CONTRACT. Engine-agnostic scene spec.

in : beats, pose, tiles_cached, facts
out: scene_spec -- camera keyframes derived FROM the solved pose, tileset ref,
     fact anchors in world coordinates, data-motion tracks
gate: every camera keyframe is traceable to the solved pose; no hand-authored
     numbers. Fact anchors resolve to coordinates inside world_bbox.
why : this is what keeps the renderer swappable. Unreal, Blender and CesiumJS
     each consume this spec; none of them defines it.
"""

R2_DOC = """CONTRACT. Render, fanned out over variants.

in : scene_spec
out: renders{variant_id: path}, render_log
gate: each variant decodes, has the expected frame count, and is not a black or
     frozen sequence.
notes: engine behind an HTTP service, same shape as ComfyUI. The .blend / .umap
     / CesiumJS config is a sentinel-patched template -- scene swaps are asset
     swaps, not code changes. Serial on one GPU; genuinely concurrent on two.
"""


def r3_generate(s):
    """LIVE. Assemble the selected renders into one deliverable."""
    outs = sorted(s["renders"].values())
    dest = os.path.join(os.path.dirname(outs[0]), "assembled.mp4")
    lst = dest + ".txt"
    with open(lst, "w") as f:
        for p in outs:
            f.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lst, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", dest],
                   check=True)
    return {"assembled": dest}


def r3_gate(s):
    p = s.get("assembled")
    ok = bool(p) and os.path.exists(p) and os.path.getsize(p) > 10_000
    return Verdict(ok=ok, score=1.0 if ok else 0.0,
                   blocking=[] if ok else ["assembly produced no usable file"])


# ═══════════════════════════════════════════════ PHASE JUDGE — the existing refinery gate

def j1_generate(s):
    """LIVE. Score the assembled piece with the measurement layer built today:
    DOVER technical + aesthetic, ResMem memorability, saliency-entropy attention."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    scorer = os.path.join(root, ".venv-score", "bin", "python")
    cmd = [scorer, "-m", "score.cli", s["assembled"], "--json"]
    if s.get("corpus_path"):
        cmd += ["--corpus", s["corpus_path"]]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root)
    if r.returncode != 0:
        raise RuntimeError(f"scorer failed: {r.stderr[-800:]}")
    row = json.loads(r.stdout.strip().splitlines()[-1])[0]
    return {"scorecard": row, "percentiles": row.get("pct", {})}


def j1_gate(s):
    sc = s["scorecard"]
    return Verdict(ok=not sc["hard_flags"] and not sc["unmeasured"],
                   score=sc["composite"], findings=sc["deficiencies"],
                   blocking=sc["hard_flags"] + [f"{a} UNMEASURED" for a in sc["unmeasured"]])


# axis -> the stage that owns fixing it. Routing, not retrying.
OWNER = {"technical": "R2_RENDER", "aesthetic": "R1_STAGE",
         "attention": "S2_SCRIPT", "memorability": "S1_GROUND",
         "slideshow": "S2_SCRIPT", "pose": "G3_SOLVE"}


def j2_generate(s):
    sc = s["scorecard"]
    if sc["hard_flags"]:
        worst = "slideshow" if any("slideshow" in f for f in sc["hard_flags"]) else "technical"
    elif sc["deficiencies"]:
        worst = sorted(sc["axes"], key=lambda a: sc["axes"][a])[0]
    else:
        return {"verdict": "ship"}
    return {"verdict": f"reenter:{OWNER.get(worst, 'R2_RENDER')}"}


def j2_gate(s):
    return Verdict(ok=True, score=1.0)


def j3_generate(s):
    """LIVE. The deliverable is a NODE, never a side script."""
    man = {"run_id": s.get("run_id"), "artifact": s.get("assembled"),
           "pose": s.get("pose"), "metres_per_px": s.get("metres_per_px"),
           "facts": s.get("facts", []), "scorecard": s.get("scorecard"),
           "percentiles": s.get("percentiles"), "verdict": s.get("verdict")}
    p = os.path.splitext(s["assembled"])[0] + ".manifest.json"
    json.dump(man, open(p, "w"), indent=1)
    return {"published": {"manifest": p, "artifact": s["assembled"]}}


def j3_gate(s):
    return Verdict(ok=bool(s.get("published")), score=1.0)


STAGES = [
    Stage("G1_LOCATE", (), ("pose_prior",), g1_generate, g1_gate,
          budget=1, tool="exiftool + vanishing-point solve"),
    Stage("G2_WORLD", ("pose_prior",), ("tileset_url", "tiles_cached", "world_bbox", "subject_tags", "subject_outer"),
          g2_generate, g2_gate, budget=2, tool="OSM Overpass + OSM API (Cesium ion later)"),
    Stage("G3_SOLVE", ("pose_prior", "subject_outer"), ("pose", "pose_candidates", "match_report"),
          g3_generate, g3_gate, budget=1, tool="footprint solve (mesh match later)"),
    Stage("G4_SCALE", ("pose",), ("metres_per_px", "scale_evidence"),
          g4_generate, g4_gate, budget=1, tool="deterministic"),
    Stage("S1_GROUND", ("pose", "world_bbox"), ("facts",),
          _todo("S1_GROUND"), _todo("S1_GROUND"), _todo("S1_GROUND"), budget=2,
          tool="retrieval + Qwen composition"),
    Stage("S2_SCRIPT", ("facts", "pose", "metres_per_px"), ("beats",),
          _todo("S2_SCRIPT"), _todo("S2_SCRIPT"), _todo("S2_SCRIPT"), budget=3,
          tool="Qwen3.8-27B"),
    Stage("R1_STAGE", ("beats", "pose", "tiles_cached"), ("scene_spec",),
          _todo("R1_STAGE"), _todo("R1_STAGE"), budget=2, tool="deterministic"),
    Stage("R2_RENDER", ("scene_spec",), ("renders", "render_log"),
          _todo("R2_RENDER"), _todo("R2_RENDER"), _todo("R2_RENDER"), budget=2,
          tool="Unreal/Cesium | Blender | CesiumJS"),
    Stage("R3_COMPOSITE", ("renders",), ("assembled",), r3_generate, r3_gate,
          budget=1, tool="ffmpeg"),
    Stage("J1_SCORE", ("assembled",), ("scorecard", "percentiles"), j1_generate, j1_gate,
          budget=1, tool="DOVER + ResMem + saliency"),
    Stage("J2_VERDICT", ("scorecard",), ("verdict",), j2_generate, j2_gate,
          budget=1, tool="deterministic"),
    Stage("J3_PUBLISH", ("assembled",), ("published",), j3_generate, j3_gate,
          budget=1, tool="deterministic"),
]

STATUS = {s.name: (LIVE if s.generate.__name__ != "f" else CONTRACT) for s in STAGES}
