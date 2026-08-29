"""State for the Cesium geo-pipeline.

One object flows through every stage. Nodes return partial dicts; LangGraph
merges them. Fields are grouped by the stage that OWNS the write -- a field
written by two stages is the modularity violation, not a convenience.
"""
from __future__ import annotations
from typing import TypedDict


class Pose(TypedDict, total=False):
    lat: float; lon: float; alt: float          # WGS84, from the file
    h_accuracy_m: float                          # reported horizontal accuracy
    yaw: float; pitch: float; roll: float        # degrees; yaw is SOLVED, not read
    fx: float; fy: float; cx: float; cy: float   # pixels, from EXIF lens data
    hfov_deg: float
    solved: bool
    inliers: int                                 # the evidence the solve is real
    reproj_px: float


class Fact(TypedDict, total=False):
    text: str
    lat: float; lon: float                       # every fact has a position
    source_uri: str                              # NO URI, NO FACT. fail closed.
    retrieved_at: str
    feature_id: str                              # the OSM/Cesium feature it attaches to


class Beat(TypedDict, total=False):
    id: str
    seconds: float
    data_motion: str        # WHAT MOVES. not the camera. the tagline, as a contract.
    camera: dict            # derived from the solved pose, never hand-keyframed
    anchors: list           # fact ids surfacing in this beat
    accept: dict            # per-beat gate contract


class GeoState(TypedDict, total=False):
    # --- inputs
    source: str                  # the photo/clip
    run_id: str
    corpus_path: str

    # --- G1 locate
    pose_prior: Pose
    vp_evidence: dict            # vertical vanishing point + supporting segment count

    # --- G2 world
    tileset_url: str
    tiles_cached: str            # local cache dir, content-addressed
    world_bbox: list

    # --- G3 solve   (generate candidate poses -> match -> refine)
    pose: Pose
    pose_candidates: list
    match_report: dict

    # --- G4 scale
    metres_per_px: float         # THE ruler the footage never had
    scale_evidence: dict

    # --- S1 ground
    facts: list                  # list[Fact]; uncited entries are dropped, not kept

    # --- S2 script
    beats: list                  # list[Beat] -- a linked list, each conditioned on the last

    # --- R1 stage
    scene_spec: dict             # engine-agnostic; the .blend/.umap is a render target

    # --- R2 render
    renders: dict                # variant_id -> path
    render_log: list

    # --- R3 composite
    assembled: str

    # --- J1..J3 judge
    scorecard: dict
    percentiles: dict
    verdict: str                 # "ship" | "reenter:<stage>" | "escalate"
    published: dict

    # --- bookkeeping
    stage_marker: str
    budget: dict                 # per-stage refine budgets
    log: list
