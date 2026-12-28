"""Does torch.compile work, compute the same thing and help? Four small model types plus a CNN with batch norm, 3 seeds
each, through tune(..., try_compile=True). Run on an idle Mac: python experiments/compile_probe.py"""
import json
import sys

import torch
import torch.nn as nn
from gate_calibration import cnn, lstm, mlp, transformer

from maclerate import system_info, tune


def cnn_bn(seed):
    _, loss_fn, batches = cnn(seed)
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 4))
    return m, loss_fn, batches


rows = []
for name, build in [("mlp", mlp), ("cnn", cnn), ("cnn_bn", cnn_bn), ("transformer", transformer), ("lstm", lstm)]:
    for seed in range(3):
        c = tune(*build(seed), precisions=("fp32",), steps=60, warmup=10, try_compile=True)
        k = c.candidates[-1]
        rows.append({"model": name, "seed": seed, "status": k.status, "speedup": k.speedup and round(k.speedup, 3), "eager_ms": round(c.baseline.step_ms, 2),
                     "compiled_ms": k.step_ms and round(k.step_ms, 2), "note": "; ".join(k.reasons + c.warnings)})
        print(rows[-1], flush=True)
out = f"experiments/compile_probe_torch{torch.__version__.split('+')[0]}.json"
json.dump({"chip": system_info()["chip"], "torch": torch.__version__, "device": c.device, "rows": rows}, open(out, "w"), indent=1)
