"""Batch-size sweep: how many samples per second at each batch size, and where more stops paying off.

Changing the batch size changes the optimisation (gradient noise, sensible learning rate), so unlike a precision change
it cannot be judged by "the loss looks the same". This module reports throughput and memory only, and says so.
"""
from __future__ import annotations

import copy
import gc
import statistics
import time
from dataclasses import dataclass, field

import torch

from .bench import _device, _sync
from .tune import _to_device


@dataclass
class SizeResult:
    size: int
    status: str                      # "ok" or "oom"
    step_ms: float | None = None     # median ms per training step
    samples_per_s: float | None = None
    memory_mb: float | None = None   # peak GPU memory in use, when the backend reports it


@dataclass
class BatchSweep:
    device: str
    rows: list
    tolerance: float = 0.05
    warnings: list = field(default_factory=list)

    @property
    def best(self):
        ok = [r for r in self.rows if r.status == "ok"]
        return max(ok, key=lambda r: r.samples_per_s) if ok else None

    @property
    def recommended(self):
        """The smallest size whose throughput is within `tolerance` of the best. Bigger batches that gain almost nothing
        only cost memory and change the optimisation."""
        return pick_size(self.rows, self.tolerance)

    def to_dict(self):
        return {"device": self.device, "tolerance": self.tolerance, "warnings": self.warnings,
                "recommended": self.recommended.size if self.recommended else None,
                "rows": [r.__dict__ for r in self.rows]}

    def __str__(self):
        lines = [f"maclerate batch sweep on {self.device}",
                 f"{'size':>7}{'status':>8}{'ms/step':>10}{'samples/s':>12}{'mem MB':>9}"]
        for r in self.rows:
            ms = f"{r.step_ms:.1f}" if r.step_ms else "-"
            sps = f"{r.samples_per_s:,.0f}" if r.samples_per_s else "-"
            mem = f"{r.memory_mb:,.0f}" if r.memory_mb is not None else "-"
            lines.append(f"{r.size:>7}{r.status:>8}{ms:>10}{sps:>12}{mem:>9}")
        rec = self.recommended
        if rec:
            lines.append(f"recommended: {rec.size} (within {self.tolerance:.0%} of the best throughput)")
        lines.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(lines)


def pick_size(rows, tolerance=0.05):
    ok = [r for r in rows if r.status == "ok"]
    if not ok:
        return None
    top = max(r.samples_per_s for r in ok)
    return min((r for r in ok if r.samples_per_s >= (1 - tolerance) * top), key=lambda r: r.size)


def _is_oom(exc):
    return "out of memory" in str(exc).lower() or isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ()))


def _memory_mb(device):
    try:
        if device == "mps":
            return torch.mps.current_allocated_memory() / 2**20
        if device == "cuda":
            return torch.cuda.max_memory_allocated() / 2**20
    except Exception:
        return None
    return None


def _free(device):
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def sweep_batch_size(model, loss_fn, make_batch, sizes=None, *, steps=8, warmup=3, optimizer_fn=None, device=None,
                     tolerance=0.05):
    """Time training steps at growing batch sizes until one runs out of memory.

    make_batch: callable size -> a batch (tensor, tuple, list or dict) with that many samples.
    sizes: sizes to try, in increasing order. Default: powers of two from 8 to 4096.
    A failure that is not an out-of-memory error is raised, because it points at a bug in loss_fn or make_batch.
    """
    device = _device(device)
    sizes = list(sizes) if sizes else [2 ** k for k in range(3, 13)]
    make_opt = optimizer_fn or (lambda params: torch.optim.AdamW(params, lr=1e-3))
    rows = []
    for size in sizes:
        m = copy.deepcopy(model).to(device)
        m.train()
        opt = make_opt(m.parameters())
        try:
            batch = _to_device(make_batch(size), device)
            times = []
            for i in range(steps):
                _sync(device)
                t0 = time.perf_counter()
                loss = loss_fn(m, batch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss.item()
                _sync(device)
                if i >= warmup:
                    times.append((time.perf_counter() - t0) * 1000)
            ms = statistics.median(times)
            rows.append(SizeResult(size, "ok", ms, size / (ms / 1000), _memory_mb(device)))
        except Exception as exc:
            if not _is_oom(exc):
                raise
            rows.append(SizeResult(size, "oom"))
            del m, opt
            _free(device)
            break
        del m, opt, batch, loss
        _free(device)
    sweep = BatchSweep(device, rows, tolerance)
    if sweep.best is None:
        sweep.warnings.append("even the smallest batch size ran out of memory")
    elif rows[-1].status != "oom":
        sweep.warnings.append("no size ran out of memory; larger sizes were not tried")
    sweep.warnings.append(
        "a different batch size changes the optimisation: re-check your learning rate and validation metric")
    return sweep
