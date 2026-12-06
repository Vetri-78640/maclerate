"""The correctness gate: decide whether a faster configuration still trains the same model.

A candidate is compared with the fp32 baseline, trained from the same initial weights on the same batches.
It must pass three checks. Each failure carries a plain-language reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Gate:
    """Tolerances for the correctness checks. The defaults are documented in docs/GATE.md.

    first_loss_rtol: allowed relative difference of the first-step loss (forward pass equivalence).
    min_progress_ratio: the candidate must achieve at least this fraction of the baseline's loss reduction.
    tail: how many final steps are averaged to measure progress (reduces step-to-step noise).
    """

    first_loss_rtol: float = 0.02
    min_progress_ratio: float = 0.9
    tail: int = 5
    warnings: list = field(default_factory=list, repr=False)


def _tail_mean(curve, k):
    k = max(1, min(k, len(curve)))
    return sum(curve[-k:]) / k


def check(baseline, candidate, gate=None):
    """Return (passed, reasons). `baseline` and `candidate` are lists of per-step training losses."""
    gate = gate or Gate()
    reasons = []
    if len(candidate) != len(baseline):
        return False, [f"loss curve has {len(candidate)} steps, baseline has {len(baseline)}"]
    if not all(math.isfinite(x) for x in candidate):
        bad = next(i for i, x in enumerate(candidate) if not math.isfinite(x))
        return False, [f"loss became non-finite at step {bad}"]
    if not all(math.isfinite(x) for x in baseline):
        return False, ["the fp32 baseline itself produced a non-finite loss, so nothing can be judged"]

    l0b, l0c = baseline[0], candidate[0]
    if abs(l0c - l0b) > gate.first_loss_rtol * max(abs(l0b), 1e-12):
        reasons.append(
            f"first-step loss {l0c:.6g} differs from baseline {l0b:.6g} by more than {gate.first_loss_rtol:.0%}")

    progress_b = l0b - _tail_mean(baseline, gate.tail)
    progress_c = candidate[0] - _tail_mean(candidate, gate.tail)
    if progress_b <= 1e-12 * max(abs(l0b), 1.0):
        gate.warnings.append("the baseline made no measurable progress, so the training-progress check was skipped")
    else:
        ratio = progress_c / progress_b
        if ratio < gate.min_progress_ratio:
            reasons.append(
                f"training stalled: it reduced the loss by {ratio:.1%} of what fp32 did "
                f"(needs at least {gate.min_progress_ratio:.0%})")
    return (not reasons), reasons
