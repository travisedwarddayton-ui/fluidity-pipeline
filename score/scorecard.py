"""VisualScorecard — same contract as factory.improve.scorecard.Scorecard so
`build_improvement_loop(run_fn, score_fn, improve_fn)` drives visual artifacts
with zero changes to the convergence machinery.

Two rules that separate this from a quality number:

  1. `targets` are NEVER literals. They are populated from corpus percentiles
     (score.corpus). An invented threshold proves nothing.
  2. An axis that could not be measured is `unmeasured`, and unmeasured BLOCKS
     convergence. It is never scored as a pass.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class VisualScorecard:
    axes: dict = field(default_factory=dict)          # axis -> raw score
    detail: dict = field(default_factory=dict)        # axis -> sub-metrics, transparent
    hard_flags: list = field(default_factory=list)    # defects: veto at any composite
    unmeasured: list = field(default_factory=list)    # axes whose model was unavailable
    targets: dict = field(default_factory=dict)       # from corpus percentiles
    percentiles: dict = field(default_factory=dict)   # where this lands in the corpus

    @property
    def composite(self) -> float:
        if not self.axes:
            return 0.0
        return round(sum(self.axes.values()) / len(self.axes), 4)

    @property
    def deficiencies(self) -> list:
        """Everything blocking convergence. Empty == ship."""
        out = [f"{a} {self.axes[a]:.3f}<{self.targets[a]:.3f}"
               for a in self.axes
               if a in self.targets and self.axes[a] < self.targets[a]]
        out += [f"{a} UNMEASURED" for a in self.unmeasured]
        out += self.hard_flags
        return out

    def line(self) -> str:
        ax = "  ".join(f"{k}={v:.3f}" for k, v in sorted(self.axes.items()))
        return (f"composite={self.composite}  {ax}  "
                f"hard={len(self.hard_flags)} unmeasured={len(self.unmeasured)}")

    def worst_axis(self) -> str | None:
        """Which axis is furthest below its target — drives F3 stage routing."""
        gaps = {a: self.targets[a] - self.axes[a] for a in self.axes
                if a in self.targets and self.axes[a] < self.targets[a]}
        return max(gaps, key=gaps.get) if gaps else None
