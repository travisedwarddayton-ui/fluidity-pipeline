# The Refinery — engineering design

**Status:** ARCHITECTURE, awaiting sign-off. No implementation code written.
**Date:** 2026-08-29
**Extends:** `fluidity-pipeline` (the canonical closed-loop GenAI video architecture).
**Reuses:** `factory-graph/src/factory/improve/loop.py` (convergence loop, verbatim).

---

## 1. The defect this fixes

The as-built clip graph is `ingest → prompt → generate → qc → adjust↺ → post`.
Its gate (`nodes/qc.py`) asks the VLM one question:

> *"Is anything broken? Face melt, morphing, extra limbs, flicker, frozen frame."*

That is a **defect gate**. A clip with no melted fingers passes. A clip with no melted
fingers is not thereby *arresting*. The brief is the second question, and a defect
checklist cannot answer it. Three structural consequences:

| Gap | As-built | Required |
|---|---|---|
| Gate semantics | boolean `qc_passed` | scored on continuous axes |
| Search strategy | 1 generation, retry **on failure** | fan-out N, score all, **select best** |
| Bar | absolute, implicit, invented | **percentile against a measured reference corpus** |
| Refinement | RIFE interpolation only | a chain of restoration models, each a stage |
| Assembly | `xfade` between clips | generative FLF2V bridges (his own rule) |

The fourth row matters most for the brief. There is currently **no refinement chain at
all** — `post.py` interpolates and muxes. "Refinement factory" is not a rename of the
existing pipeline; it is the missing half.

## 2. You cannot exceed what you have not measured

"Competes with and exceeds the current visual competition" is a **comparative** claim.
An absolute threshold invented by me is exactly the substituted-metric failure: my
proxy at 100% is not his condition met.

So the accept bar is defined as: **the piece must score above the Pth percentile of a
named reference corpus, on every axis, using the identical measurement code.**

The corpus is an input, not a constant. Naming it is a decision for Travis (§13).
The machine is corpus-agnostic — that is what stops it overfitting to one look.

## 3. The measurement stack

Four axes. Every one is a published model trained on **human** judgements, not a
heuristic I invented. The VLM never grades the output — it is a worker, not a judge.
Gates are deterministic code over model scores. This is the green-theater guard.

| Axis | Model | Human grounding | Runs on |
|---|---|---|---|
| **Technical** | DOVER — Technical branch (TQE) | SRCC 0.88–0.91 vs MOS on KoNViD-1k / LSVQ / YouTube-UGC | GPU, ~0.5 GB |
| **Aesthetic** | DOVER — Aesthetic branch (AQE), cross-checked by Q-Align/OneAlign IAA | both trained on human MOS; Q-Align is SOTA on IQA+IAA+VQA | GPU, ~8 GB (Q-Align) |
| **Attentional pull** | ViNet-S + ViNet-A ensemble → **saliency entropy** | eye-tracking (DHF1K, Hollywood-2); ViASNet establishes entropy as the failure-to-engage signal | GPU, 36 MB + 148 MB, >1000 fps |
| **Memorability** | ResMem | rank corr 0.679 vs human 0.68 — effectively human-level; memorability is intrinsic and consistent across viewers | CPU, ~250 MB |

**Saliency entropy is the load-bearing metric for "eye-capturing".** Per ViASNet: low
entropy means viewers agree where to look; high entropy means attention scatters and
the scene fails to engage. It is computed per frame, so it also yields a *retention
curve* — where in the clip attention falls apart.

Alongside the models, deterministic cinematography proxies computed in-house (no
weights, no drift): first-frame stopping power, motion-energy curve, cut rhythm,
luma/contrast distribution, palette harmony, and **subject–saliency agreement** (is the
thing the shot is about the thing the eye actually goes to?).

### 3.1 The visual Scorecard

Reuses `factory.improve.scorecard.Scorecard` **unchanged** — `axes: dict[str,float]`,
`hard_flags: list[str]`, `targets: dict[str,float]`, `.composite`, `.deficiencies`.
Only the scoring functions are new. This is deliberate: it means
`build_improvement_loop(run_fn, score_fn, improve_fn)` from `improve/loop.py` drives
visual artifacts with **zero changes to the convergence machinery**, including its
regression guard (emit the best artifact seen, never the last).

```python
class VisualScorecard(Scorecard):
    targets = {"technical": P50, "aesthetic": P75, "attention": P75, "memorability": P50}
    # targets are populated at runtime from the benchmark corpus percentiles — never literals
```

`hard_flags` carry the old defect gate. A defect is not a low score; it is a **blocker**
that forbids convergence at any composite. Face melt at composite 95 still fails.

## 4. Topology

His shape — *phases are linked lists of stages, each stage is a model, each stage has
steps* — maps onto the house pattern exactly:

```
Phase  = ordered chain of Stages        (linked list; each stage's commit feeds the next)
Stage  = one model + its steps, wrapped in generate → evaluate(GATE) → refine↺(budget) → commit
Steps  = the model calls and deterministic transforms inside one stage
```

Every stage is the same kernel. A stage is never a single model call — that is the thin
router failure. Six phases:

```
A INTAKE      A1 benchmark ─► A2 ingest ─► A3 read
B DESIGN      B1 concept×N ─► B2 shotplan ─► B3 contract
C GENERATE    C1 keyframe×N ─► C2 motion×N (Send fan-out) ─► C3 select top-k
D REFINE      D1 restore ─► D2 detail ─► D3 deflicker ─► D4 interpolate ─► D5 grade ─► D6 reframe
E COMPOSE     E1 bridge ─► E2 assemble ─► E3 sound
F ADJUDICATE  F1 score ─► F2 compare ─► F3 verdict ─► F4 publish
                                            │
                                            └── re-enter the OWNING stage, not the top
```

### 4.1 The routing map is what makes it converge

`F3 verdict` does not return "fail". It returns *which axis failed* and re-enters the
stage that owns that axis. Blind re-rolls are the thing his hypothesis-first rule
forbids; this is the explicit-adjustment version.

| Failing axis | Diagnosis | Owning stage | Adjustment passed back |
|---|---|---|---|
| technical | compression, softness, artifacts | **D1** restore | stronger restoration pass |
| aesthetic | flat grade, muddy palette | **D5** grade | target palette from the corpus |
| aesthetic | weak composition | **B1** concept | regenerate concept, keep subject |
| attention (high entropy) | eye has nowhere to land | **D6** reframe | recrop onto the saliency peak |
| attention (peak off-subject) | eye goes to the wrong thing | **B2** shotplan | re-stage the beat |
| memorability | content is generic | **B1** concept | memorability is a *content* property; post cannot fix it |
| motion weak / off-message | slideshow, not animation | **C2** motion | stronger motion contract, fresh seeds |
| `hard_flag` defect | melt / morph / identity drift | **C2** motion | existing QC adjustment path |

Memorability routing to B1 is the important one: no amount of grading rescues a boring
idea, and a factory that pretends otherwise burns GPU hours polishing the wrong thing.

## 5. State schema

Extends `PipelineState`; the clip graph runs unchanged as a **subgraph** at C2.

```python
class Axis(TypedDict):
    technical: float; aesthetic: float; attention: float; memorability: float

class Candidate(TypedDict):
    id: str                      # content-hash of (stage, seed, inputs) — the idempotency key
    path: str
    seed: int
    scores: Axis
    entropy_curve: list[float]   # per-frame saliency entropy
    salient_xy: list[tuple]      # per-frame saliency peak, drives D6
    hard_flags: list[str]

class RefineryState(TypedDict, total=False):
    # --- A intake
    corpus_id: str               # which reference corpus defines the bar
    corpus_pcts: dict            # {axis: {p50, p75, p90}} — computed, never literal
    brief: str
    source_paths: list[str]
    read: dict                   # VLM: subject, palette, composition, motion affordances

    # --- B design
    concepts: list[dict]         # N concept variants, scored
    shotplan: list[dict]         # beats: linked list, each with a motion contract
    contracts: list[dict]        # per-beat QC contract + accept thresholds

    # --- C generate
    candidates: dict[str, list[Candidate]]   # beat_id -> candidates
    selected: dict[str, Candidate]

    # --- D refine
    refined: dict[str, Candidate]
    refine_log: list[dict]       # per-stage Δ on every axis — proves each stage earns its GPU time

    # --- E compose
    bridges: dict[str, str]
    assembled: str

    # --- F adjudicate
    scorecard: VisualScorecard
    percentiles: Axis            # where this lands in the corpus
    verdict: str                 # "ship" | "reenter:<stage>" | "escalate"
    published: dict

    # --- bookkeeping
    run_id: str; stage_marker: str; budget: dict; log: list
```

`refine_log` is not decoration. Every D-stage must show a **measured positive Δ** on at
least one axis or it is disabled for that run. A refinement stage that cannot prove it
improved anything is burning a 4090 for nothing, and on this box that is a real cost.

## 6. Model registry — a stage is a config swap

Mirrors fluidity's existing rule (model swaps are JSON swaps, not code changes).

```python
REGISTRY = {
  "read":       {"model": "Qwen2.5-VL",  "backend": "vllm|llama.cpp", "vram": "cpu-ok"},
  "concept":    {"model": "qwen3.8-27b", "backend": "vllm:8000",      "vram": "resident"},
  "keyframe":   {"model": "FLUX.1-nf4",  "backend": "diffusers",      "vram": "exclusive"},
  "motion":     {"model": "Wan2.2-TI2V-5B", "workflow": "wan22_ti2v_5b.json", "vram": "exclusive"},
  "bridge":     {"model": "Wan2.1-FLF2V-14B", "workflow": "wan21_flf2v_14b.json", "vram": "exclusive"},
  "restore":    {"model": "SeedVR2-3B-fp8", "backend": "comfy",       "vram": "exclusive"},
  "interpolate":{"model": "RIFE",        "backend": "ncnn-vulkan",    "vram": "small"},
  "score.tech": {"model": "DOVER",       "vram": "small"},
  "score.aes":  {"model": "Q-Align/OneAlign", "vram": "8GB"},
  "score.attn": {"model": "ViNet-S+ViNet-A",  "vram": "small"},
  "score.mem":  {"model": "ResMem",      "backend": "cpu"},
}
```

Installed today: Wan 2.2 TI2V-5B, Wan 2.1 FLF2V-14B fp8, umt5 encoder, both VAEs.
**Missing and required:** SeedVR2 (+ its ComfyUI node), DOVER, Q-Align, ViNet, ResMem.
Estimated footprint ~25–30 GB against **120 GB free** on `/mnt/projects` — fits, but the
disk is at 87% and this is the second-largest thing on it.

## 7. VRAM sequencing — the hard operational constraint

One 4090. vLLM currently holds 22.6 of 24.5 GB at `gpu-memory-utilization 0.90`, which
must not be raised. Nothing in phases C, D or E may run while vLLM squats the card.

The sequencer is a **graph-level lock**, not per-node ad-hoc `pkill`:

```
acquire_gpu(mode)  →  route through gpu_swap_service :8098  →  release
  mode "chat"      vLLM resident            (A3 read, B1 concept)
  mode "exclusive" vLLM asleep, card free   (C1, C2, D1, E1)
  mode "score"     small models only        (C3, F1)
```

Scoring models are deliberately chosen small or CPU-capable (ViNet 36 MB, ResMem CPU,
DOVER ~0.5 GB) so the **selection loop never fights the generator for the card**. That
is a design constraint, not an accident: fan-out-and-select is only affordable if
scoring is cheap.

Violating the sequencer is the documented way to freeze this box. The lock is
serialised and fail-closed: no lock, no generation.

## 8. Idempotency and resume

- Every candidate id is `sha256(stage, model, inputs, seed, params)`. Re-running a stage
  with identical inputs is a **cache hit**, not a regeneration.
- `stage_marker` in state; the graph resumes at the first incomplete stage.
- Artifacts are content-addressed on disk under `runs/<run_id>/<stage>/<id>.*`.
- Re-running the whole factory converges to the same output. Re-running a *failed* run
  resumes; it does not restart.
- The existing factory already skips finished beats — this generalises that to every
  stage rather than just beats.

## 9. Failure modes

| Failure | Behaviour |
|---|---|
| VLM unreachable | **FAIL CLOSED.** The current auto-pass is a defect: an unreachable judge silently ships unjudged work. Auto-pass is removed. |
| Scoring model missing | stage disabled, axis marked `unmeasured`, convergence **blocked** — never scored as passing |
| Corpus absent | refuse to run: there is no bar, so "exceeds" is unprovable |
| ComfyUI down | escalate with the exact HTTP failure; no silent fallback |
| GPU lock unavailable | queue, do not force; never kill a resident model |
| All N candidates below bar | re-enter the owning stage; after budget, **escalate with the scorecard** — never downgrade the bar |
| Malformed model JSON | one reparse, then hard-fail that candidate (not the run) |
| Disk below 20 GB | refuse to start a generation phase |

## 10. Acceptance tests

1. **Bar is real** — inject a corpus of known-good clips; assert `corpus_pcts` computed, not literal.
2. **Selection beats retry** — with N=6 candidates, assert the selected clip's composite ≥ max of the six, and > the composite of a single-shot run on the same seed budget.
3. **Every D-stage earns its place** — assert `refine_log` shows positive Δ on ≥1 axis, or the stage self-disables.
4. **Routing is specific** — synthetically depress each axis; assert `verdict` names the correct owning stage from §4.1.
5. **Regression guard** — force a late iteration to score worse; assert the emitted artifact is the earlier, better one.
6. **Hard flags dominate** — a clip with face melt and composite 95 must NOT converge.
7. **Fail closed** — kill the VLM; assert the run escalates, does not ship.
8. **Idempotent** — run twice, assert identical output hashes and zero regeneration.
9. **N>1 generalisation** — run the unchanged factory on a second, unseen source of a
   different subject and aspect. A single-source run proves nothing.

Test 9 is the one that decides whether this is a machine or one polished artifact.

## 11. What this is not

- Not a rewrite of `fluidity-pipeline`. The clip graph runs unchanged as the C2 subgraph.
- Not a new parallel system. The convergence loop, the scorecard shape and the ComfyUI
  workflow-JSON contract are reused as-is.
- Not metric-scaled to a claim of "best". It claims exactly one thing: **above the Pth
  percentile of a named corpus, on axes measured by published human-grounded models.**

## 12. Build order

1. `score/` — the four scorers + `VisualScorecard`. Nothing else can be built first,
   because until scoring exists there is no bar and no selection.
2. `A1 benchmark` — corpus scoring, percentile derivation.
3. `C3 select` — fan-out and selection on the existing generator. **This alone should
   produce a visible quality jump with no new generation models.**
4. `D1 restore` (SeedVR2) + `refine_log` Δ proof.
5. `F` adjudication and the routing map.
6. `D5 grade`, `D6 reframe`, `E1 bridge`.

Step 3 is the cheapest large win and should be validated before anything is downloaded.

## 13. Decisions needed from Travis

1. **The corpus.** What is "the current visual competition"? A named set of reference
   clips is the only thing that turns "exceeds" into a measurement. Default proposal if
   unspecified: his own best shipped work as the floor, so the bar is "beats what we
   already ship" — honest, immediately available, and never fabricated.
2. **The percentile.** P75 per axis is the proposed accept bar; P90 is achievable but
   multiplies GPU hours per accepted clip.
3. **Disk.** ~25–30 GB of new weights against 120 GB free at 87% used.
4. **`fluidity-pipeline` is not a git repository.** Production code, uncommitted,
   including the pilgrimage runs. This should be `git init` + a versioned branch before
   any of the above lands.
