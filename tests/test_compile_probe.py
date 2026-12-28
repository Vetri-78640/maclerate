import copy

import pytest
import torch
import torch.nn as nn

from maclerate import probe_compile, tune

real_compile = torch.compile
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


@pytest.fixture(autouse=True)
def _clean_compiler():
    torch.compiler.reset()


def _toy():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))
    x = torch.randn(64, 16)
    return model, (lambda m, b: ((m(b[0]) - b[1]) ** 2).mean()), (x, x[:, :4].sum(1, keepdim=True))


def _use(monkeypatch, backend):
    """Replace the default compiler, so these tests need no C++ or Metal compiler."""
    monkeypatch.setattr(torch, "compile", lambda m, backend=backend: real_compile(m, backend=backend))


def _wrong_gradients(gm, example_inputs):
    """Right outputs, gradients 8 times too large: the fault seen on MPS with torch 2.10."""
    return lambda *args: tuple(o + 7 * (o - o.detach()) for o in gm(*args))


def _broken(gm, example_inputs):
    raise RuntimeError("SyntaxError: program_source:12: use of undeclared identifier")


def test_a_correct_compiler_passes_every_time(monkeypatch):
    _use(monkeypatch, "eager")
    model, loss_fn, batch = _toy()
    for _ in range(2):   # a cached graph from the first call must not look like "nothing compiled"
        probe = probe_compile(model, loss_fn, batch, device="cpu")
        assert probe.ok and probe.first_step_s > 0 and not probe.warnings


def test_wrong_gradients_with_a_right_loss_are_caught(monkeypatch):
    _use(monkeypatch, _wrong_gradients)
    probe = probe_compile(*_toy(), device="cpu")
    assert probe.status == "wrong" and "gradient" in probe.reason


def test_the_error_text_is_reported(monkeypatch):
    _use(monkeypatch, _broken)
    probe = probe_compile(*_toy(), device="cpu")
    assert probe.status == "failed" and "undeclared identifier" in probe.reason
    assert "undeclared identifier" in probe.error


def test_a_failed_compile_does_not_disable_the_next_one(monkeypatch):
    """After a failure torch silently stops compiling other models in the process until torch.compiler.reset()."""
    _use(monkeypatch, _broken)
    assert probe_compile(*_toy(), device="cpu").status == "failed"
    graphs = []
    model, _, (x, _) = _toy()
    real_compile(model, backend=lambda gm, inputs: graphs.append(gm) or gm.forward)(x)
    assert graphs


def test_a_loss_that_bypasses_the_compiled_forward_is_skipped(monkeypatch):
    _use(monkeypatch, "eager")
    model, _, batch = _toy()
    probe = probe_compile(nn.ModuleDict({"net": model}), lambda m, b: m.net(b[0]).pow(2).mean(), batch, device="cpu")
    assert probe.status == "skipped"


def test_probe_does_not_modify_the_model(monkeypatch):
    _use(monkeypatch, "eager")
    model, loss_fn, batch = _toy()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    probe_compile(model, loss_fn, batch, device="cpu")
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("backend, status", [("eager", "ok"), (_wrong_gradients, "rejected"), (_broken, "failed")])
def test_tune_uses_compile_only_when_the_probe_passes(monkeypatch, backend, status):
    _use(monkeypatch, backend)
    model, loss_fn, batch = _toy()
    report = tune(model, loss_fn, [batch], precisions=("fp32",), steps=12, warmup=2, device="cpu", try_compile=True)
    cand = report.candidates[-1]
    assert cand.precision == "fp32+compile" and cand.status == status
    assert bool(cand.step_ms) == (status == "ok") and bool(cand.reasons) == (status != "ok")
    assert status == "ok" or report.best is report.baseline


def test_compile_is_off_by_default():
    model, loss_fn, batch = _toy()
    report = tune(model, loss_fn, [batch], precisions=("fp32",), steps=8, warmup=2, device="cpu")
    assert [c.precision for c in report.candidates] == ["fp32"]


@pytest.mark.mps
@needs_mps
def test_probe_agrees_with_the_cpu_on_conv_bias_gradients():
    """torch 2.10 on MPS returns the right loss and an 8 times too large bias gradient here; torch 2.16 is correct.
    Whatever the version does, the probe must say ok exactly when the compiled gradient matches the CPU."""
    torch.manual_seed(0)
    model, x = nn.Conv2d(3, 8, 3, padding=1), torch.randn(128, 3, 8, 8)

    def loss_fn(m, b):
        return m(b).pow(2).mean()

    def bias_grad(device):
        m = nn.Conv2d(3, 8, 3, padding=1).to(device)
        m.load_state_dict(model.state_dict())
        loss_fn(torch.compile(m) if device == "mps" else m, x.to(device)).backward()
        return m.bias.grad.cpu()

    correct = torch.allclose(bias_grad("mps"), bias_grad("cpu"), rtol=1e-2)
    probe = probe_compile(model, loss_fn, x, device="mps")
    assert probe.status == ("ok" if correct else "wrong"), probe.reason


@pytest.mark.mps
@needs_mps
def test_dropout_is_compared_in_eval_mode_on_mps():
    """The normal model is the reference, and it can be wrong itself: on GitHub's virtual GPU a plain Linear layer
    differs from the CPU. The probe must then report a mismatch."""
    net, loss_fn, batch = _toy()
    model = nn.Sequential(net[0], nn.Dropout(0.3), net[2]).eval()
    on_cpu = loss_fn(model, batch).item()
    on_gpu = loss_fn(copy.deepcopy(model).to("mps"), [t.to("mps") for t in batch]).item()
    probe = probe_compile(model, loss_fn, batch, device="mps")
    assert "eval mode" in probe.warnings[0]
    assert probe.status == ("ok" if on_gpu == pytest.approx(on_cpu, rel=1e-3) else "wrong"), probe.reason
