import json

import pytest
import torch

from maclerate import matmul_tflops, run_matmul_bench, system_info
from maclerate.cli import main


def test_system_info_has_keys():
    info = system_info()
    assert {"platform", "machine", "python", "torch", "mps_available"} <= set(info)


def test_matmul_positive_on_cpu():
    assert matmul_tflops(torch.float32, n=128, iters=2, device="cpu") > 0


def test_bench_reports_every_precision():
    out = run_matmul_bench(device="cpu", n=128, iters=2, repeats=3)
    assert {"fp32", "fp16", "bf16", "device", "n", "repeats"} <= set(out)


def test_bench_reports_median_and_spread():
    out = run_matmul_bench(device="cpu", n=128, iters=2, repeats=4)
    v = out["fp32"]
    assert out["repeats"] == 4 and v["min"] <= v["median"] <= v["max"] and v["min"] > 0


def test_failed_precision_is_reported_and_the_cli_stays_readable(monkeypatch, capsys):
    import maclerate.bench as bench

    real = bench.matmul_tflops

    def flaky(dtype, **kw):
        if dtype == torch.float16:
            raise RuntimeError("fp16 not supported here")
        return real(dtype, **kw)

    monkeypatch.setattr(bench, "matmul_tflops", flaky)
    out = bench.run_matmul_bench(device="cpu", n=64, iters=1, repeats=2)
    assert out["fp16"] == "failed: RuntimeError" and isinstance(out["fp32"], dict)
    from maclerate.cli import format_bench
    text = format_bench(out)
    assert "fp16: failed: RuntimeError" in text and "fp32:" in text and "TFLOPS" in text


def test_cli_info_prints_json(capsys):
    main(["info"])
    assert "torch" in json.loads(capsys.readouterr().out)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_matmul_on_mps():
    assert matmul_tflops(torch.float32, n=512, iters=2, device="mps") > 0
