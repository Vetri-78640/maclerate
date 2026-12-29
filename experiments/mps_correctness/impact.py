"""Do the silent gradient faults change the final model? Same initial weights and batches, with and without the fault.

impact.py DATA_DIR OUT.jsonl SCENARIO CONDITION SEEDS
  tabular   MLP that starts with LayerNorm, Covertype (50k train, 50k test rows)
  frozen    new LayerNorm + linear head on a frozen transformer body, Fashion-MNIST classes 5 to 9
  cnn       small CNN, Fashion-MNIST (20k train, 10k test images)
  cnn_bn    the same CNN with BatchNorm
Conditions: plain (tabular, frozen: normal training; cnn: torch.compile) and avoided (the input asks for a gradient;
cnn: not compiled). On torch 2.10 "plain" has the fault. "avoided" runs the same version without it.
"""
import gzip
import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
DEV = "mps"
EPOCHS = {"tabular": 5, "frozen": 5, "cnn": 3, "cnn_bn": 1}   # compiled BatchNorm is very slow on torch 2.10
OPTIMIZERS = {
    "adamw": lambda p: torch.optim.AdamW(p, lr=1e-3),
    "sgd": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
}


def fashion(folder, split):
    with gzip.open(f"{folder}/{split}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    with gzip.open(f"{folder}/{split}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return torch.tensor(x / 255.0, dtype=torch.float32).sub(0.286).div(0.353), torch.tensor(y.astype(np.int64))


def covertype(folder):
    cache = f"{folder}/covtype.npy"
    if not os.path.exists(cache):
        np.save(cache, np.loadtxt(f"{folder}/covtype.data.gz", delimiter=",", dtype=np.int16))
    d = np.load(cache)[np.random.default_rng(0).permutation(581012)[:100_000]]
    x, y = torch.tensor(d[:, :54], dtype=torch.float32), torch.tensor(d[:, 54].astype(np.int64)) - 1
    m, s = x[:50_000, :10].mean(0), x[:50_000, :10].std(0)
    x[:, :10] = (x[:, :10] - m) / s
    return x[:50_000], y[:50_000], x[50_000:], y[50_000:]


class Body(nn.Module):
    """A small vision transformer; its mean token is the feature."""
    def __init__(self, d=64):
        super().__init__()
        self.patch, self.pos = nn.Conv2d(1, d, 4, stride=4), nn.Parameter(torch.randn(49, d) * 0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(3))

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return x.mean(1)


def features(folder):
    """Train the body on classes 0 to 4, freeze it, and return its features for classes 5 to 9."""
    cache = f"{folder}/frozen_features.pt"
    if not os.path.exists(cache):
        (x, y), (xt, yt) = fashion(folder, "train"), fashion(folder, "t10k")
        torch.manual_seed(0)
        body, head = Body().to(DEV), nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 5)).to(DEV)
        old, params = (y < 5).nonzero()[:, 0], [*body.parameters(), *head.parameters()]
        opt = torch.optim.AdamW(params, lr=1e-3)
        for _ in range(4):
            for i in old[torch.randperm(len(old))].split(256):
                opt.zero_grad()
                F.cross_entropy(head(body(x[i].to(DEV))), y[i].to(DEV)).backward()
                opt.step()
        with torch.no_grad():
            tr, te = (torch.cat([body(b.to(DEV)).cpu() for b in a[l >= 5].split(1000)]) for a, l in ((x, y), (xt, yt)))
        torch.save((tr, y[y >= 5] - 5, te, yt[yt >= 5] - 5), cache)
    return torch.load(cache)


def cnn(bn):
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), *([nn.BatchNorm2d(o)] if bn else []), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 64), nn.Flatten(), nn.Linear(576, 10))


def build(scenario):
    if scenario == "tabular":
        def block(i, o):
            return [nn.LayerNorm(i), nn.Linear(i, o), nn.GELU()]
        return nn.Sequential(*block(54, 256), *block(256, 256), nn.LayerNorm(256), nn.Linear(256, 7))
    if scenario == "frozen":
        return nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 5))
    return cnn(scenario == "cnn_bn")


def train(scenario, data, optimizer, seed, avoid):
    x, y, xt, yt = data
    is_cnn = scenario.startswith("cnn")
    torch.manual_seed(seed)
    model = build(scenario).to(DEV)
    if is_cnn and not avoid:
        torch.compiler.reset()
    call = torch.compile(model) if is_cnn and not avoid else model
    opt = OPTIMIZERS[optimizer](model.parameters())
    order, size = torch.Generator().manual_seed(seed), 128 if is_cnn else 256
    losses = []
    for _ in range(EPOCHS[scenario]):
        for i in torch.randperm(len(x), generator=order).split(size):
            if len(i) < size:
                continue
            i = i.to(DEV)
            opt.zero_grad()
            loss = F.cross_entropy(call(x[i].requires_grad_(avoid and not is_cnn)), y[i])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    losses = torch.stack(losses).cpu()
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(b) for b in xt.split(2000)])
    return {"acc": (out.argmax(1) == yt).float().mean().item(), "test_loss": F.cross_entropy(out, yt).item(),
            "first_loss": losses[0].item(), "last_loss": losses[-50:].mean().item(),
            "nonfinite_steps": int((~losses.isfinite()).sum()), "steps": len(losses)}


if __name__ == "__main__":
    folder, path, scenario, condition, seeds = *sys.argv[1:5], int(sys.argv[5])
    if scenario == "tabular":
        data = covertype(folder)
    elif scenario == "frozen":
        data = features(folder)
    else:
        (x, y), (xt, yt) = fashion(folder, "train"), fashion(folder, "t10k")
        data = x[:20_000], y[:20_000], xt, yt
    data = [t.to(DEV) for t in data]
    for seed in range(seeds):
        for optimizer in OPTIMIZERS:
            r = {"torch": torch.__version__, "scenario": scenario, "condition": condition, "optimizer": optimizer, "seed": seed}
            r.update(train(scenario, data, optimizer, seed, condition == "avoided"))
            with open(path, "a") as f:
                f.write(json.dumps(r) + "\n")
