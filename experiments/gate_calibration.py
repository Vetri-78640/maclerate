"""How far does a healthy fp16 or bf16 run stay from fp32? Measures the training-progress ratio on four model types,
several seeds each, so the gate's default threshold rests on data. Run: python experiments/gate_calibration.py"""
import json
import sys

import torch
import torch.nn as nn

sys.path.insert(0, "src")
from maclerate import tune  # noqa: E402


def mlp(seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(512, 64, generator=g); y = x[:, :8].sum(1, keepdim=True) + 0.1 * torch.randn(512, 1, generator=g)
    return m, (lambda mm, b: ((mm(b[0]) - b[1]) ** 2).mean()), [(x, y)]


def cnn(seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4))
    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(128, 1, 16, 16, generator=g); y = (x[:, :, :8].mean((1, 2, 3)) > 0).long() * 2 + (x[:, :, :, :8].mean((1, 2, 3)) > 0).long()
    return m, (lambda mm, b: nn.functional.cross_entropy(mm(b[0]), b[1])), [(x, y)]


def transformer(seed):
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50, 64)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, 0.0, batch_first=True, norm_first=True), 2,
                                             enable_nested_tensor=False)
            self.out = nn.Linear(64, 50)

        def forward(self, t):
            return self.out(self.enc(self.emb(t)))

    g = torch.Generator().manual_seed(seed + 100)
    t = torch.randint(0, 50, (64, 24), generator=g)
    return Net(), (lambda mm, b: nn.functional.cross_entropy(mm(b[:, :-1]).reshape(-1, 50), b[:, 1:].reshape(-1))), [t]


def lstm(seed):
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(8, 64, batch_first=True)
            self.out = nn.Linear(64, 1)

        def forward(self, x):
            return self.out(self.rnn(x)[0][:, -1])

    g = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(128, 20, 8, generator=g)
    return Net(), (lambda mm, b: ((mm(b[0]) - b[1]) ** 2).mean()), [(x, x[:, :5].sum((1, 2)).unsqueeze(1))]


if __name__ == "__main__":
    rows = []
    for name, build in [("mlp", mlp), ("cnn", cnn), ("transformer", transformer), ("lstm", lstm)]:
        for seed in range(4):
            model, loss_fn, batches = build(seed)
            r = tune(model, loss_fn, batches, steps=40, warmup=5)
            b = r.baseline.losses
            for c in r.candidates[1:]:
                if c.status == "failed":
                    rows.append({"model": name, "seed": seed, "precision": c.precision, "failed": c.reasons[0]}); continue
                pb = b[0] - sum(b[-5:]) / 5; pc = c.losses[0] - sum(c.losses[-5:]) / 5
                rows.append({"model": name, "seed": seed, "precision": c.precision, "progress_ratio": round(pc / pb, 4), "speedup": round(c.speedup, 3),
                             "status": c.status})
            print(name, seed, flush=True)
    json.dump(rows, open("experiments/gate_calibration.json", "w"), indent=1)
    for p in ("fp16", "bf16"):
        for name in ("mlp", "cnn", "transformer", "lstm"):
            v = [r["progress_ratio"] for r in rows if r["model"] == name and r["precision"] == p and "progress_ratio" in r]
            print(f"{p} {name:12s} progress ratio: min {min(v):.3f} median {sorted(v)[len(v)//2]:.3f} max {max(v):.3f} (n={len(v)})")
