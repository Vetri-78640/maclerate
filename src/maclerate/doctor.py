"""Does this torch compute the right gradients on this Mac?

Some torch versions compute a wrong gradient on Apple GPUs without any error. doctor() runs the cases that were wrong in
experiments/mps_correctness as small checks on this machine. Given a model, it also compares one training step of that
model with the CPU.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bench import _device
from .compile_probe import _gradient_errors, _step
from .system import system_info

LIMIT = 1e-2   # largest relative error that still counts as correct


def _finite(error):
    return error if math.isfinite(error) else None


def _show(error):
    return "not finite" if error is None else f"error {error:.2g}"


def _r(*shape):
    return torch.randn(*shape)


def _both(device, fn, *inputs, grads=()):
    """Output of fn(*inputs) and the gradients of the inputs listed in `grads`: ([on the CPU], [on the device])."""
    results = []
    for d in ("cpu", device):
        xs = [x.detach().clone().to(d).requires_grad_(i in grads) for i, x in enumerate(inputs)]
        out = fn(*xs)
        if grads:
            (out * torch.linspace(-1, 2, out.numel(), device=d).view(out.shape)).sum().backward()
        results.append([out] + [xs[i].grad for i in grads])
    return results


def _compiled(device, fn, *inputs, grads=()):
    """The same for fn on the device: ([normal], [compiled])."""
    results = []
    torch.compiler.reset()
    try:
        for f in (fn, torch.compile(fn)):
            xs = [x.detach().clone().to(device).requires_grad_(i in grads) for i, x in enumerate(inputs)]
            out = f(*xs)
            if grads:
                (out * torch.linspace(-1, 2, out.numel(), device=device).view(out.shape)).sum().backward()
            results.append([out] + [xs[i].grad for i in grads])
    finally:
        torch.compiler.reset()
    return results


def _lstm_gradient(device):
    """LSTM dropout is random, so the gradient is compared with a finite difference under a fixed seed."""
    lstm = nn.LSTM(4, 4, 2, dropout=0.5).to(device)
    x, d = _r(3, 2, 4).to(device).requires_grad_(), _r(3, 2, 4).to(device)

    def loss(z):
        torch.manual_seed(42)
        return lstm(z)[0].sum()

    loss(x).backward()
    with torch.no_grad():
        slope = (loss(x + 1e-2 * d) - loss(x - 1e-2 * d)) / 2e-2
    return [slope], [(x.grad * d).sum()]


def _lstm_eval(device):
    lstm, x = nn.LSTM(4, 8, 2, dropout=0.5), _r(5, 2, 4)
    expected = copy.deepcopy(lstm).eval()(x)[0]
    lstm.to(device).train()(x.to(device))
    return [expected], [lstm.eval()(x.to(device))[0]]


def _attention(q, k, v):
    return F.scaled_dot_product_attention(*(t.permute(0, 2, 1, 3) for t in (q, k, v)))


def _index_add(x):
    zeros = torch.zeros(1, dtype=torch.long, device=x.device)
    return torch.zeros(1, device=x.device).index_add(0, zeros, x.mean(-1))


# name, pytorch issue (None if we found no report), what to do, check(device) -> (expected tensors, computed tensors)
CHECKS = (
    ("LayerNorm whose input needs no gradient", 183825,
     "call x.requires_grad_() on its input, or use torch 2.13 or newer",
     lambda d: _both(d, lambda x, w, b: F.layer_norm(x, (64,), w, b), _r(32, 64), torch.ones(64), torch.zeros(64),
                     grads=(1, 2))),
    ("Linear with bias", 192934,
     "write x @ w.T + b instead; seen on virtual Macs with macOS 26, such as GitHub's runners",
     lambda d: _both(d, F.linear, _r(64, 16), _r(32, 16), _r(32), grads=(0, 1, 2))),
    ("Linear with a transposed weight", 161640,
     "call .contiguous() on the weight, or use torch 2.10 or newer",
     lambda d: _both(d, lambda x, w: F.linear(x, w.t()), _r(64, 32), _r(32, 16), grads=(0, 1))),
    ("attention on permuted inputs", 181133,
     "call .contiguous() on q, k and v, or use torch 2.12 or newer",
     lambda d: _both(d, _attention, _r(84, 3, 3, 64), _r(84, 3, 3, 64), _r(84, 3, 3, 64))),
    ("gradient of a multilayer LSTM with dropout", 190056,
     "stack one-layer LSTMs with nn.Dropout between them, or use torch 2.14.1 or newer", _lstm_gradient),
    ("multilayer LSTM with dropout in eval mode", 180744,
     "set lstm.dropout = 0 for evaluation, or use torch 2.13 or newer", _lstm_eval),
    ("grouped convolution with a tall kernel", 188335,
     "use torch 2.14.1 or newer",
     lambda d: _both(d, lambda x, w: F.conv2d(x, w, groups=8), torch.rand(2, 8, 256, 101), _r(16, 1, 256, 1))),
    ("1D linear interpolation", 201764,
     "use torch 2.16 or newer",
     lambda d: _both(d, lambda x: F.interpolate(x, size=29, mode="linear"), torch.arange(9.0).view(1, 1, 9))),
    ("embedding_bag with scale_grad_by_freq", 190061,
     "do not use scale_grad_by_freq; still wrong in torch 2.16",
     lambda d: _both(d, lambda w: F.embedding_bag(torch.tensor([[1, 1]], device=w.device), w, mode="sum",
                                                  scale_grad_by_freq=True), _r(4, 3), grads=(0,))),
    ("torch.compile: bias of a convolution", None,
     "do not compile models with convolutions, or use torch 2.12 or newer",
     lambda d: _compiled(d, lambda x, w, b, w2: F.conv2d(F.conv2d(x, w, b, padding=1).relu(), w2),
                         _r(32, 3, 16, 16), _r(16, 3, 3, 3), _r(16), _r(8, 16, 3, 3), grads=(1, 2, 3))),
    ("torch.compile: sum over a broadcast", 170360,
     "do not compile the model, or use torch 2.12 or newer",
     lambda d: _compiled(d, lambda a, b: (a[:, None] - b[None, :]).sum(), _r(32), _r(64))),
    ("torch.compile: index_add after a mean", 201455,
     "do not compile the model, or use torch 2.16 or newer", lambda d: _compiled(d, _index_add, torch.ones(1, 64))),
)


@dataclass
class Finding:
    name: str
    status: str                  # "ok", "wrong" or "not run" (raised an error, which is not silent)
    error: float | None = None   # largest relative error over the output and the gradients; None if not finite
    issue: int | None = None
    advice: str = ""
    detail: str = ""


@dataclass
class ModelFinding:
    status: str                  # "ok", "wrong", "failed" (raised an error on the GPU) or "not checked"
    loss_error: float | None = None
    wrong: dict = field(default_factory=dict)   # parameter name -> (layer type, relative error)
    parameters: int = 0
    detail: str = ""


@dataclass
class DoctorReport:
    system: dict
    findings: list
    model: ModelFinding | None = None

    @property
    def wrong(self):
        return [f for f in self.findings if f.status == "wrong"]

    @property
    def ok(self):
        """True if no check was wrong and the model, if there is one, was compared and matches."""
        return not self.wrong and (self.model is None or self.model.status == "ok")

    def to_dict(self):
        return {"system": self.system, "findings": [asdict(f) for f in self.findings],
                "model": asdict(self.model) if self.model else None}

    def __str__(self):
        s = self.system
        lines = [f"maclerate doctor: {s['chip'] or s['machine']}, macOS {s['macos']}, torch {s['torch']}", ""]
        for f in self.findings:
            note = {"wrong": _show(f.error), "not run": f.detail}.get(f.status, "")
            lines.append(f"{f.status:<9}{f.name:<46}{note}".rstrip())
            if f.status == "wrong":
                lines.append(f"{'':<9}fix: {f.advice}" + (f" (pytorch #{f.issue})" if f.issue else ""))
        ran = sum(f.status != "not run" for f in self.findings)
        lines += ["", f"Wrong on this machine: {len(self.wrong)} of {ran} checks."]
        if self.wrong:
            lines.append("These give no error message. Your model is affected only if it does the same thing.")
        if self.model:
            m = self.model
            lines += ["", f"your model: {m.status}" + (f", {m.detail}" if m.detail else "")]
            lines += [f"{'':<9}{n} ({layer}) {_show(e)}" for n, (layer, e) in m.wrong.items()]
        return "\n".join(lines)


def _run(name, issue, advice, check, device):
    torch.manual_seed(0)
    try:
        expected, got = check(device)
        pairs = [(e.detach().cpu().double(), g.detach().cpu().double()) for e, g in zip(expected, got)]
        errors = [((g - e).norm() / e.norm().clamp_min(1e-12)).item() for e, g in pairs]
    except Exception as exc:
        return Finding(name, "not run", None, issue, advice, type(exc).__name__)
    ok = all(e <= LIMIT for e in errors)   # False for NaN too
    return Finding(name, "ok" if ok else "wrong", _finite(max(errors, key=lambda e: math.inf if e != e else e)), issue,
                   advice)


def _check_model(model, loss_fn, batch, device):
    from .tune import _to_device

    def run(d, seed, training):
        m = copy.deepcopy(model).to(d).train(training)
        return _step(m, m, loss_fn, _to_device(batch, d), d, seed)

    note = ""
    for training in (True, False):
        loss, grads = run("cpu", 0, training)
        if run("cpu", 1, training)[0] == loss:
            break
        note = "compared in eval mode because the model is random in training mode"
    else:
        return ModelFinding("not checked", detail="the loss is random even in eval mode")
    try:
        loss_d, grads_d = run(device, 0, training)
    except Exception as exc:
        return ModelFinding("failed", detail=f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}")
    loss_error = abs(loss_d - loss) / max(abs(loss), 1e-12)
    errors = _gradient_errors(grads, grads_d)
    layers = {f"{m}.{p}" if m else p: type(mod).__name__
              for m, mod in model.named_modules() for p, _ in mod.named_parameters(recurse=False)}
    wrong = {n: (layers.get(n, "?"), _finite(e)) for n, e in errors.items() if not e <= LIMIT}
    same_loss = loss_error <= LIMIT
    if wrong or not same_loss:
        note = (f"{len(wrong)} of {len(errors)} gradients are wrong and the loss is "
                f"{'right' if same_loss else 'wrong'}") + (f"; {note}" if note else "")
    return ModelFinding("wrong" if wrong or not same_loss else "ok", _finite(loss_error), wrong, len(errors), note)


def doctor(model=None, loss_fn=None, batch=None, *, device=None):
    """Check this machine for silent errors, and optionally one training step of `model` against the CPU.

    `loss_fn(model, batch)` returns a scalar loss, as in tune(). The model is copied and never changed. Like
    probe_compile, this calls torch.compiler.reset(), so functions compiled earlier are compiled again.
    """
    device = _device(device)
    if model is not None and (loss_fn is None or batch is None):
        raise ValueError("to check a model, pass doctor(model, loss_fn, batch)")
    findings = [_run(*check, device) for check in CHECKS]
    checked = None if model is None else _check_model(model, loss_fn, batch, device)
    return DoctorReport(system_info(), findings, checked)
