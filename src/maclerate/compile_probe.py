"""Does torch.compile work on this model, and does it compute the same thing?

A compiled model can run without any error, return exactly the right loss and still have wrong gradients. Measured on an
M3 Pro with torch 2.10: the bias gradient of a compiled Conv2d was 8 times too large. AdamW rescales gradients, so the
loss curve hides it. The probe therefore compares gradients, not only losses.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import torch

from .bench import _device, _sync


@dataclass
class CompileProbe:
    status: str                      # "ok", "wrong" (different result), "failed" (raised) or "skipped" (no graph)
    reason: str = ""
    error: str = ""                  # full error text when status is "failed"
    first_step_s: float | None = None   # seconds for the first compiled step, which includes compiling
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return self.status == "ok"


def _step(model, call, loss_fn, batch, device, seed):
    """One forward and backward pass through `call`; return the loss and the gradients of `model`."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    loss = loss_fn(call, batch)
    loss.backward()
    _sync(device)
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _gradient_errors(expected, got):
    """Relative error of every gradient. Gradients that are zero up to rounding are measured against the total norm."""
    norms = {n: g.norm().item() for n, g in expected.items()}
    floor = 1e-3 * sum(v * v for v in norms.values()) ** 0.5
    return {n: (got[n].to(g.device) - g).norm().item() / max(norms[n], floor, 1e-30) if n in got else float("inf")
            for n, g in expected.items()}


def _difference(normal, compiled, loss_rtol, grad_rtol):
    """Describe the first way the compiled step differs from the normal one, or return None."""
    (loss, grads), (loss_c, grads_c) = normal, compiled
    if not abs(loss_c - loss) <= loss_rtol * max(abs(loss), 1e-12):   # written so that NaN counts as different
        return f"compiled loss {loss_c:.6g} differs from {loss:.6g}"
    if grads.keys() != grads_c.keys():
        return "the compiled model gives gradients to a different set of parameters"
    errors = _gradient_errors(grads, grads_c)
    bad = [n for n, e in errors.items() if not e <= grad_rtol]
    if bad:
        worst = max(bad, key=lambda n: errors[n])
        return (f"compiled gradient of {worst} is wrong: norm {grads_c[worst].norm().item():.4g} instead of "
                f"{grads[worst].norm().item():.4g} ({len(bad)} of {len(errors)} parameters differ)")
    return None


def probe_compile(model, loss_fn, batch, *, device=None, seed=0, loss_rtol=1e-3, grad_rtol=1e-2):
    """Compile a copy of `model` and compare one fp32 training step with the normal model. Returns a CompileProbe.

    A model that is random in training mode (dropout) draws other random numbers when compiled, so it is compared in
    eval mode instead, and the report carries a warning.

    This calls torch.compiler.reset() before and after, so functions compiled earlier are compiled again on their next
    call. It is needed: after one failed or empty compile, torch silently stops compiling other models in the process.
    """
    from .tune import _to_device

    device = _device(device)
    batch = _to_device(batch, device)
    graphs = 0

    def count_graphs(gm, example_inputs):
        nonlocal graphs
        graphs += 1
        return gm.forward

    def fresh(training):
        return copy.deepcopy(model).to(device).train(training)

    warnings, first = [], None
    torch.compiler.reset()
    try:
        m = fresh(True)
        _step(m, torch.compile(m, backend=count_graphs), loss_fn, batch, device, seed)
        if not graphs:
            return CompileProbe("skipped", "torch.compile found nothing to compile in this model")
        for training in (True, False):
            m = fresh(training)
            normal = _step(m, m, loss_fn, batch, device, seed)
            m = fresh(training)
            t0 = time.perf_counter()
            compiled = _step(m, torch.compile(m), loss_fn, batch, device, seed)
            first = first or time.perf_counter() - t0
            diff = _difference(normal, compiled, loss_rtol, grad_rtol)
            if diff is None:
                return CompileProbe("ok", first_step_s=first, warnings=warnings)
            m = fresh(training)
            if not training or _step(m, m, loss_fn, batch, device, seed + 1)[0] == normal[0]:
                return CompileProbe("wrong", diff, first_step_s=first, warnings=warnings)
            warnings.append("the model is random in training mode (for example dropout), so the compiled gradients "
                            "were compared in eval mode")
    except Exception as exc:  # a model that cannot be compiled is a result, not a crash
        text = " ".join(str(exc).split())
        return CompileProbe("failed", f"{type(exc).__name__}: {text[:200]}", str(exc), first, warnings)
    finally:
        torch.compiler.reset()
