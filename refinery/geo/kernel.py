"""The stage kernel.

Every stage in this pipeline is the SAME four-node subgraph:

    generate -> evaluate(GATE) -> [pass] commit
                     |
                  [weak] refine -> evaluate  (budgeted loop)
                     |
                  [budget spent] escalate

A stage is never one call. If the topology of a stage is a single function, it
is a router wearing a graph's clothes, and it will not converge -- it will just
pass whatever the first attempt produced.

Three properties the kernel enforces so no stage has to remember them:
  * BUDGET      refine loops are bounded and the bound is per-stage
  * REGRESSION  the best artifact seen is kept, never the last one
  * EVIDENCE    a gate returns findings, not a boolean, so refine has something
                to act on and escalation can say WHY
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph


@dataclass
class Verdict:
    ok: bool
    score: float = 0.0
    findings: list = field(default_factory=list)   # what refine must fix
    blocking: list = field(default_factory=list)   # hard: cannot pass at any score

    @property
    def strong(self) -> bool:
        return self.ok and not self.blocking


@dataclass
class Stage:
    """A stage declares its contract. The kernel supplies the machinery."""
    name: str
    reads: tuple                      # state keys it consumes -- checked at runtime
    writes: tuple                     # state keys it owns -- a key has ONE owner
    generate: Callable                # (state) -> partial dict
    gate: Callable                    # (state) -> Verdict
    refine: Callable | None = None    # (state, verdict) -> partial dict
    budget: int = 2
    tool: str = ""                    # which model/service serves it


def build_stage(st: Stage):
    """Compile one Stage into its four-node subgraph."""
    key = f"_{st.name}"

    # NOTE: nodes merge explicitly ({**s, **out}). The kernel is generic over the
    # caller's state type, so it cannot rely on a schema's reducers to carry
    # untouched keys through -- an unannotated channel replaces rather than
    # merges, which silently drops everything a stage did not write.
    def _gen(s):
        missing = [k for k in st.reads if k not in s]
        if missing:
            raise KeyError(f"{st.name}: missing required state {missing}")
        out = dict(st.generate(s))
        out[f"{key}_iter"] = s.get(f"{key}_iter", 0) + 1
        return {**s, **out}

    def _eval(s):
        v = st.gate(s)
        best = s.get(f"{key}_best_score", -1e9)
        out = {f"{key}_verdict": v}
        if v.score > best:                                  # regression guard
            out[f"{key}_best_score"] = v.score
            out[f"{key}_best"] = copy.deepcopy({k: s.get(k) for k in st.writes})
        return {**s, **out}

    def _route(s):
        v: Verdict = s[f"{key}_verdict"]
        if v.strong:
            return "commit"
        if st.refine is None or s.get(f"{key}_iter", 1) >= st.budget:
            return "escalate"
        return "refine"

    def _refine(s):
        return {**s, **dict(st.refine(s, s[f"{key}_verdict"]))}

    def _commit(s):
        return {**s, "stage_marker": st.name,
                "log": s.get("log", []) + [f"{st.name}: committed "
                                           f"score={s[f'{key}_verdict'].score:.3f}"]}

    def _escalate(s):
        v: Verdict = s[f"{key}_verdict"]
        # emit the BEST artifact seen, and say exactly what remained wrong with it
        restore = s.get(f"{key}_best") or {}
        return {**s, **{k: v2 for k, v2 in restore.items() if v2 is not None},
                "verdict": f"escalate:{st.name}",
                "log": s.get("log", []) + [
                    f"{st.name}: ESCALATED after {s.get(f'{key}_iter',1)} attempts; "
                    f"blocking={v.blocking or v.findings}"]}

    g = StateGraph(dict)
    g.add_node("generate", _gen); g.add_node("evaluate", _eval)
    g.add_node("refine", _refine); g.add_node("commit", _commit)
    g.add_node("escalate", _escalate)
    g.add_edge(START, "generate"); g.add_edge("generate", "evaluate")
    g.add_conditional_edges("evaluate", _route,
                            {"commit": "commit", "refine": "refine", "escalate": "escalate"})
    g.add_edge("refine", "evaluate")
    g.add_edge("commit", END); g.add_edge("escalate", END)
    return g.compile()
