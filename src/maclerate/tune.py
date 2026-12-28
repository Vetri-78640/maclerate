"""tune(): time training under different precisions and keep the fastest one that passes the correctness gate."""
from __future__ import annotations

import copy
import statistics
import time
from dataclasses import dataclass, field

import torch

from .bench import _device, _sync
from .compile_probe import probe_compile
from .gate import Gate, check

AUTOCAST = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
COMPILED = "fp32+compile"


@dataclass
class Candidate:
    precision: str
    status: str = "pending"          # "ok", "rejected" (wrong result), "failed" (raised an error) or "skipped"
    step_ms: float | None = None     # median ms per training step, warm-up excluded
    speedup: float | None = None     # baseline step time divided by this step time
    losses: list = field(default_factory=list)
    reasons: list = field(default_factory=list)


@dataclass
class TuneReport:
    device: str
    steps: int
    candidates: list
    warnings: list = field(default_factory=list)
    min_speedup: float = 1.10

    @property
    def baseline(self):
        return self.candidates[0]

    @property
    def best(self):
        """The recommended candidate: the fastest one that passed the gate AND is at least `min_speedup` times
        faster than fp32. Differences smaller than run-to-run noise (about 10 percent on a laptop) are not worth
        a change, so otherwise this is the fp32 baseline."""
        ok = [c for c in self.candidates[1:] if c.status == "ok" and c.speedup >= self.min_speedup]
        return min(ok, key=lambda c: c.step_ms) if ok else self.baseline

    def to_dict(self):
        return {
            "device": self.device, "steps": self.steps, "best": self.best.precision, "warnings": self.warnings,
            "candidates": [{"precision": c.precision, "status": c.status, "step_ms": c.step_ms, "speedup": c.speedup,
                            "reasons": c.reasons, "first_loss": c.losses[0] if c.losses else None,
                            "last_loss": c.losses[-1] if c.losses else None} for c in self.candidates],
        }

    def __str__(self):
        w = max(10, max(len(c.precision) for c in self.candidates) + 2)
        rows = [f"maclerate tune on {self.device}, {self.steps} training steps per candidate",
                f"{'precision':<{w}}{'status':<10}{'ms/step':>9}{'speedup':>9}  notes"]
        for c in self.candidates:
            ms = f"{c.step_ms:.1f}" if c.step_ms else "-"
            sp = f"{c.speedup:.2f}x" if c.speedup else "-"
            rows.append(f"{c.precision:<{w}}{c.status:<10}{ms:>9}{sp:>9}  {'; '.join(c.reasons)}")
        if self.best is self.baseline:
            rows.append(f"best: fp32 (no passing candidate was at least {self.min_speedup:.2f}x faster)")
        else:
            rows.append(f"best: {self.best.precision} ({self.best.speedup:.2f}x over fp32)")
        rows.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(rows)


def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _train(model, init_state, loss_fn, batches, make_opt, precision, steps, warmup, device, seed):
    m = copy.deepcopy(model).to(device)
    m.load_state_dict(init_state)
    m.train()
    opt = make_opt(m.parameters())
    torch.manual_seed(seed)
    call = torch.compile(m) if precision == COMPILED else m
    dtype = None if precision == COMPILED else AUTOCAST[precision]
    losses, times = [], []
    for i in range(steps):
        batch = batches[i % len(batches)]
        _sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None):
            loss = loss_fn(call, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        value = loss.item()   # also synchronises, so the step is fully timed
        _sync(device)
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
        losses.append(value)
    return losses, statistics.median(times)


def tune(model, loss_fn, batches, *, precisions=("fp32", "fp16", "bf16"), steps=40, warmup=5,
         optimizer_fn=None, device=None, seed=0, gate=None, min_speedup=1.10, try_compile=False):
    """Train `steps` steps under each precision from identical weights and data, then return a TuneReport.

    model: an nn.Module (it is copied, never modified).
    loss_fn: callable (model, batch) -> scalar loss tensor.
    batches: a list of batches (tensors, tuples, lists or dicts); they are cycled.
    precisions: which autocast precisions to try. "fp32" must come first, it is the reference.
    min_speedup: a candidate is only recommended if it passes the gate and is at least this much faster than fp32.
    try_compile: also try torch.compile in fp32. It becomes a candidate only if probe_compile() finds that the compiled
        model has the same loss and gradients; otherwise the report says why not.
    """
    if not precisions or precisions[0] != "fp32":
        raise ValueError('precisions must start with "fp32": it is the baseline every candidate is judged against')
    if steps <= warmup + 1:
        raise ValueError("steps must be larger than warmup + 1 so there are timed steps")
    device = _device(device)
    gate = gate or Gate()
    batches = [_to_device(b, device) for b in batches]
    make_opt = optimizer_fn or (lambda params: torch.optim.AdamW(params, lr=1e-3))
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    cands = [Candidate(p) for p in precisions]
    notes = []
    if try_compile:
        probe = probe_compile(model, loss_fn, batches[0], device=device, seed=seed)
        c = Candidate(COMPILED)
        if probe.ok:
            notes = probe.warnings + [f"torch.compile took {probe.first_step_s:.1f} s before the first step finished"]
        else:
            c.status, c.reasons = ("rejected" if probe.status == "wrong" else probe.status), [probe.reason]
        cands.append(c)
    for c in cands:
        if c.status != "pending":
            continue
        try:
            c.losses, c.step_ms = _train(
                model, init_state, loss_fn, batches, make_opt, c.precision, steps, warmup, device, seed)
        except Exception as exc:  # an unsupported precision is a result, not a crash
            c.status, c.reasons = "failed", [f"{type(exc).__name__}: {str(exc)[:100]}"]
    base = cands[0]
    if base.status == "failed":
        raise RuntimeError(f"the fp32 baseline failed, so nothing can be compared: {base.reasons[0]}")
    base.status = "ok"
    base.speedup = 1.0
    for c in cands[1:]:
        if c.status != "pending":
            continue
        passed, reasons = check(base.losses, c.losses, gate)
        c.status, c.reasons = ("ok", []) if passed else ("rejected", reasons)
        c.speedup = base.step_ms / c.step_ms
    return TuneReport(device, steps, cands, list(gate.warnings) + notes, min_speedup)
