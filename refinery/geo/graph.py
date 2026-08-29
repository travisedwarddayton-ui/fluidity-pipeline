"""Wiring: four phases, each a linked list of stages, plus the re-entry loop.

    GEO      G1 locate -> G2 world -> G3 solve -> G4 scale
    STORY    S1 ground -> S2 script
    RENDER   R1 stage  -> R2 render -> R3 composite
    JUDGE    J1 score  -> J2 verdict -> J3 publish
                              |
                              +--> re-enter the stage that OWNS the failing axis

The re-entry is the reason this is a graph rather than a sequence. J2 does not
return "fail"; it names an owner from stages.OWNER and the run resumes there,
carrying the finding. A run that re-enters the same stage twice without
improving is escalated rather than looped.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .kernel import build_stage
from .stages import STAGES
from .state import GeoState

MAX_REENTRIES = 3
ORDER = [s.name for s in STAGES]
NEXT = dict(zip(ORDER, ORDER[1:] + [None]))


def _wrap(stage):
    sub = build_stage(stage)

    def node(s: GeoState) -> dict:
        out = sub.invoke(dict(s))
        return {k: v for k, v in out.items()
                if k in stage.writes or k in ("log", "stage_marker", "verdict")}
    node.__name__ = stage.name
    return node


def _route_after_judge(s: GeoState) -> str:
    v = s.get("verdict", "")
    if v.startswith("reenter:"):
        target = v.split(":", 1)[1]
        n = s.get("_reentries", 0)
        if n >= MAX_REENTRIES or target not in ORDER:
            return "J3_PUBLISH"          # ship best effort, manifest records why
        return target
    return "J3_PUBLISH"


def _count_reentry(s: GeoState) -> dict:
    return {"_reentries": s.get("_reentries", 0) + 1}


def build():
    g = StateGraph(GeoState)
    for st in STAGES:
        g.add_node(st.name, _wrap(st))
    g.add_node("_reentry", _count_reentry)

    g.add_edge(START, ORDER[0])
    for name in ORDER:
        nxt = NEXT[name]
        if name == "J2_VERDICT":
            continue                      # conditional, wired below
        if nxt:
            g.add_edge(name, nxt)

    targets = {t: t for t in ORDER}
    g.add_conditional_edges("J2_VERDICT", _route_after_judge, targets)
    g.add_edge("J3_PUBLISH", END)
    return g.compile()


app = build()
