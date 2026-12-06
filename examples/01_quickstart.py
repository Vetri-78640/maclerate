"""Ask maclerate which precision to use for a small model. Run: python examples/01_quickstart.py"""
import torch
import torch.nn as nn

from maclerate import tune

model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
x = torch.randn(512, 64)
y = x[:, :8].sum(1, keepdim=True)


def loss_fn(m, batch):
    inputs, targets = batch
    return ((m(inputs) - targets) ** 2).mean()


report = tune(model, loss_fn, [(x, y)])
print(report)
