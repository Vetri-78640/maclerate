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
    out = run_matmul_bench(device="cpu", n=128, iters=2)
    assert {"fp32", "fp16", "bf16", "device", "n"} <= set(out)


def test_cli_info_prints_json(capsys):
    main(["info"])
    assert "torch" in json.loads(capsys.readouterr().out)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_matmul_on_mps():
    assert matmul_tflops(torch.float32, n=512, iters=2, device="mps") > 0
