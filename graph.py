"""Graph wiring.

    ingest -> prompt -> generate -> qc --pass--> post -> END
                            ^          |
                            |        fail (attempts left)
                          adjust <-----+

The retry loop is the reason this is a graph and not a script: QC feedback
is folded back into the prompt, the seed is re-rolled, and the whole thing
is bounded by MAX_ATTEMPTS. Swap the generation backend (LTX-2 workflow,
Animate-14B, even a cloud API) without touching the topology.
"""
import random

from langgraph.graph import StateGraph, START, END

from config import settings
from state import PipelineState
from nodes.ingest import ingest_node
from nodes.prompt_gen import prompt_node
from nodes.generate import generate_node
from nodes.qc import qc_node
from nodes.post import post_node


def adjust_node(state: PipelineState) -> PipelineState:
    """Fold QC feedback into the next attempt: new seed, bumped counter.
    The adjustment text is consumed by prompt_node on the next pass."""
    return {
        "attempt": state.get("attempt", 1) + 1,
        "seed": random.randint(1, 2**31 - 1),
        "log": state.get("log", [])
        + [f"adjust: retrying with feedback: {state.get('qc_adjustment', '')!r}"],
    }


def route_after_qc(state: PipelineState) -> str:
    if state.get("qc_passed"):
        return "post"
    if state.get("attempt", 1) >= settings.max_attempts:
        return "post"  # ship best effort; post_node logs the warning
    return "adjust"


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("ingest", ingest_node)
    g.add_node("prompt", prompt_node)
    g.add_node("generate", generate_node)
    g.add_node("qc", qc_node)
    g.add_node("adjust", adjust_node)
    g.add_node("post", post_node)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "prompt")
    g.add_edge("prompt", "generate")
    g.add_edge("generate", "qc")
    g.add_conditional_edges("qc", route_after_qc, {"post": "post", "adjust": "adjust"})
    g.add_edge("adjust", "prompt")  # re-prompt with the QC adjustment, then regenerate
    g.add_edge("post", END)

    return g.compile()


app = build_graph()
