import json

import pytest
import torch
import torch.nn as nn

from maclerate import tune


def _toy():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))
    x = torch.randn(64, 16)
    y = x[:, :4].sum(1, keepdim=True)
    return model, (lambda m, b: ((m(b[0]) - b[1]) ** 2).mean()), [(x, y)]


def test_tune_on_cpu_returns_a_report():
    model, loss_fn, batches = _toy()
    report = tune(model, loss_fn, batches, precisions=("fp32", "bf16"), steps=12, warmup=2, device="cpu")
    assert report.baseline.precision == "fp32" and report.baseline.speedup == 1.0
    assert report.best.status == "ok"
    json.dumps(report.to_dict())          # must be serialisable
    assert "fp32" in str(report) and "best:" in str(report)


def test_baseline_must_come_first():
    model, loss_fn, batches = _toy()
    with pytest.raises(ValueError, match="fp32"):
        tune(model, loss_fn, batches, precisions=("bf16", "fp32"), device="cpu")


def test_model_is_not_modified():
    model, loss_fn, batches = _toy()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tune(model, loss_fn, batches, precisions=("fp32",), steps=8, warmup=2, device="cpu")
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_unsupported_precision_is_reported_not_hidden():
    model, loss_fn, batches = _toy()
    report = tune(model, loss_fn, batches, precisions=("fp32", "nope"), steps=8, warmup=2, device="cpu")
    bad = report.candidates[1]
    assert bad.status == "failed" and bad.reasons


def test_best_is_never_slower_than_the_baseline():
    model, loss_fn, batches = _toy()
    report = tune(model, loss_fn, batches, precisions=("fp32", "bf16"), steps=12, warmup=2, device="cpu")
    assert report.best.step_ms <= report.baseline.step_ms


def test_a_win_smaller_than_the_threshold_is_not_recommended():
    model, loss_fn, batches = _toy()
    report = tune(model, loss_fn, batches, precisions=("fp32", "bf16"), steps=12, warmup=2, device="cpu",
                  min_speedup=1000.0)
    assert report.best is report.baseline and "no passing candidate" in str(report)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_silent_fp16_stall_is_caught_on_mps():
    """Regression case this project exists for: with a small loss scale, fp16 autocast on MPS runs without error
    but makes no progress, while fp32 and bf16 keep learning. Measured on an M3 Pro, torch 2.10."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
    g = torch.Generator().manual_seed(1)
    x = torch.randn(512, 64, generator=g)
    y = x[:, :8].sum(1, keepdim=True) + 0.1 * torch.randn(512, 1, generator=g)
    def small_loss(m, b):
        return ((m(b[0]) - b[1]) ** 2).mean() * 1e-7

    report = tune(model, small_loss, [(x, y)], steps=40, warmup=5, device="mps")
    by_name = {c.precision: c for c in report.candidates}
    assert by_name["fp16"].status == "rejected" and "stalled" in by_name["fp16"].reasons[0]
    assert by_name["bf16"].status == "ok"
    assert report.best.precision != "fp16"
