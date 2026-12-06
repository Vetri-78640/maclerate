"""Find the batch size where throughput stops improving. Run: python examples/03_batch_size.py"""
import torch
import torch.nn as nn

from maclerate import sweep_batch_size

model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))


def make_batch(n):
    x = torch.randn(n, 64)
    return x, x[:, :8].sum(1, keepdim=True)


def loss_fn(m, batch):
    inputs, targets = batch
    return ((m(inputs) - targets) ** 2).mean()


print(sweep_batch_size(model, loss_fn, make_batch))
