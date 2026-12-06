import json

import pytest
import torch
import torch.nn as nn

from maclerate import sweep_batch_size
from maclerate.batch import SizeResult, pick_size


def _toy():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))

    def make_batch(n):
        x = torch.randn(n, 16)
        return x, x[:, :4].sum(1, keepdim=True)

    return model, (lambda m, b: ((m(b[0]) - b[1]) ** 2).mean()), make_batch


def _rows(*pairs):
    return [SizeResult(s, "ok", 1.0, sps) for s, sps in pairs]


def test_pick_size_takes_smallest_within_tolerance():
    rows = _rows((8, 1000), (16, 1850), (32, 1990), (64, 2000))
    assert pick_size(rows, 0.05).size == 32       # 1990 is within 5% of 2000; 1850 is 7.5% below, outside


def test_pick_size_with_zero_tolerance_is_the_best():
    assert pick_size(_rows((8, 1000), (16, 2000), (32, 1500)), 0.0).size == 16


def test_pick_size_ignores_oom_rows_and_handles_none():
    rows = _rows((8, 100)) + [SizeResult(16, "oom")]
    assert pick_size(rows).size == 8
    assert pick_size([SizeResult(8, "oom")]) is None


def test_sweep_on_cpu_returns_rows_and_a_recommendation():
    model, loss_fn, make_batch = _toy()
    sweep = sweep_batch_size(model, loss_fn, make_batch, sizes=[8, 16, 32], steps=5, warmup=2, device="cpu")
    assert [r.size for r in sweep.rows] == [8, 16, 32] and all(r.status == "ok" for r in sweep.rows)
    assert sweep.recommended is not None
    json.dumps(sweep.to_dict())
    assert "recommended" in str(sweep)


def test_oom_stops_the_sweep_and_is_reported():
    model, loss_fn, make_batch = _toy()

    def limited(n):
        if n >= 32:
            raise RuntimeError("MPS backend out of memory (simulated)")
        return make_batch(n)

    sweep = sweep_batch_size(model, loss_fn, limited, sizes=[8, 16, 32, 64], steps=5, warmup=2, device="cpu")
    assert [r.status for r in sweep.rows] == ["ok", "ok", "oom"]       # 64 is never tried
    assert sweep.best.size in (8, 16)


def test_other_errors_are_not_hidden():
    model, loss_fn, make_batch = _toy()

    def broken(n):
        raise ValueError("bug in make_batch")

    with pytest.raises(ValueError, match="bug in make_batch"):
        sweep_batch_size(model, loss_fn, broken, sizes=[8], steps=5, warmup=2, device="cpu")


def test_smallest_size_out_of_memory_warns():
    model, loss_fn, _ = _toy()

    def always_oom(n):
        raise RuntimeError("out of memory")

    sweep = sweep_batch_size(model, loss_fn, always_oom, sizes=[8, 16], steps=5, warmup=2, device="cpu")
    assert sweep.best is None and sweep.recommended is None
    assert any("smallest" in w for w in sweep.warnings)


def test_warns_when_no_size_ran_out_of_memory():
    model, loss_fn, make_batch = _toy()
    sweep = sweep_batch_size(model, loss_fn, make_batch, sizes=[8, 16], steps=5, warmup=2, device="cpu")
    assert any("not tried" in w for w in sweep.warnings)
