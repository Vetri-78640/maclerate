import importlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from maclerate import doctor
from maclerate.cli import main
from maclerate.results import private_text

doc = importlib.import_module("maclerate.doctor")   # maclerate.doctor itself is the function
real_compile = torch.compile
FILES = sorted((Path(__file__).resolve().parent.parent / "results" / "doctor").glob("*.json"))


@pytest.fixture(autouse=True)
def _eager_compiler(monkeypatch):
    """Without a real backend, so that the CPU tests need no C++ compiler."""
    if not torch.backends.mps.is_available():
        monkeypatch.setattr(torch, "compile", lambda f: real_compile(f, backend="eager"))


def _mse(m, b):
    return ((m(b[0]) - b[1]) ** 2).mean()


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 1)), (torch.randn(16, 8), torch.randn(16, 1))


class _WrongLater(torch.autograd.Function):
    """Right output; the gradient is right in the first two backward passes (the CPU reference) and wrong after that."""
    calls = 0

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        _WrongLater.calls += 1
        return g if _WrongLater.calls <= 2 else 8 * g


def test_no_false_alarm_when_the_cpu_is_compared_with_itself(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda f: real_compile(f, backend="eager"))
    report = doctor(device="cpu")
    assert [f.name for f in report.findings if f.status != "ok"] == []
    assert report.ok and "Wrong on this machine: 0 of 12 checks." in str(report)


@pytest.mark.parametrize("got, status, text", [
    (torch.ones(3), "ok", ""),
    (2 * torch.ones(3), "wrong", "error 1"),
    (torch.full((3,), torch.nan), "wrong", "not finite"),
])
def test_a_check_is_judged_by_its_error(got, status, text):
    f = doc._run("x", 1, "do y", lambda d: ([torch.ones(3)], [got]), "cpu")
    report = doc.DoctorReport({"chip": "c", "macos": "1", "torch": "2"}, [f])
    assert f.status == status and text in str(report)
    assert ("fix: do y (pytorch #1)" in str(report)) == (status == "wrong")
    json.loads(json.dumps(report.to_dict(), allow_nan=False))


def test_an_exception_is_not_a_silent_error():
    def check(device):
        raise NotImplementedError
    f = doc._run("x", 1, "", check, "cpu")
    assert f.status == "not run" and f.detail == "NotImplementedError"


def test_a_correct_model_passes_and_is_not_changed(monkeypatch):
    monkeypatch.setattr(doc, "CHECKS", ())
    model, batch = _model()
    before = [p.clone() for p in model.parameters()]
    report = doctor(model, _mse, batch, device="cpu")
    assert report.ok and report.model.parameters == 4
    assert all(torch.equal(a, b) and b.grad is None for a, b in zip(before, model.parameters()))


def test_wrong_gradients_with_a_right_loss_are_reported_with_their_layer(monkeypatch):
    monkeypatch.setattr(doc, "CHECKS", ())
    monkeypatch.setattr(_WrongLater, "calls", 0)
    model, batch = _model()
    report = doctor(model, lambda m, b: ((m[1](_WrongLater.apply(m[0](b[0]))) - b[1]) ** 2).mean(), batch, device="cpu")
    assert not report.ok and set(report.model.wrong) == {"0.weight", "0.bias"}
    assert "2 of 4 gradients are wrong and the loss is right" in str(report)
    assert "0.weight (LayerNorm) error 7" in str(report)


def test_dropout_is_compared_in_eval_mode(monkeypatch):
    monkeypatch.setattr(doc, "CHECKS", ())
    model, batch = _model()
    report = doctor(nn.Sequential(model, nn.Dropout(0.5)), _mse, batch, device="cpu")
    assert report.model.status == "ok" and "eval mode" in report.model.detail


def test_a_loss_that_is_always_random_is_not_checked(monkeypatch):
    monkeypatch.setattr(doc, "CHECKS", ())
    model, batch = _model()
    report = doctor(model, lambda m, b: _mse(m, b) * torch.rand(()), batch, device="cpu")
    assert report.model.status == "not checked" and not report.ok


def test_a_model_needs_a_loss_and_a_batch():
    with pytest.raises(ValueError, match="loss_fn"):
        doctor(_model()[0], device="cpu")


@pytest.mark.parametrize("status, code", [("ok", 0), ("wrong", 1)])
def test_cli_exit_code_and_json(monkeypatch, capsys, status, code):
    monkeypatch.setattr("maclerate.cli.system_info", lambda: {"mps_available": True})
    report = doc.DoctorReport({"torch": "2"}, [doc.Finding("x", status, 0.5, 1, "y")])
    monkeypatch.setattr("maclerate.cli.doctor", lambda: report)
    assert main(["doctor", "--json"]) == code
    assert json.loads(capsys.readouterr().out)["findings"][0]["status"] == status


def test_cli_without_a_gpu(monkeypatch, capsys):
    monkeypatch.setattr("maclerate.cli.system_info", lambda: {"mps_available": False})
    assert main(["doctor"]) == 2 and "needs an Apple GPU" in capsys.readouterr().err


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_doctor_results_are_readable_and_private(path):
    d = json.loads(path.read_text())
    assert d["system"]["torch"] and d["findings"] and d["model"] is None and private_text(path) is None


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_the_layernorm_fault_is_found_in_a_model():
    """Only a LayerNorm, because Linear is wrong on the virtual GPU of GitHub's runners."""
    report = doctor(nn.LayerNorm(64), lambda m, b: (m(b) * torch.linspace(-1, 1, 64, device=b.device)).sum(),
                    torch.randn(32, 64))
    old = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 13)
    assert report.model.status == ("wrong" if old else "ok")
    assert report.findings[0].status == ("wrong" if old else "ok")
