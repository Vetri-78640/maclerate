"""A faster configuration that quietly stops learning, and how the gate catches it.

The loss is multiplied by a small constant, as happens when it is a mean over many tokens. In fp16 the gradients
underflow: training runs without any error and makes no progress. Run: python examples/02_silent_fp16_stall.py
"""
import torch
import torch.nn as nn

from maclerate import tune

model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
x = torch.randn(512, 64)
y = x[:, :8].sum(1, keepdim=True)


def small_loss(m, batch):
    inputs, targets = batch
    return ((m(inputs) - targets) ** 2).mean() * 1e-7


print(tune(model, small_loss, [(x, y)]))
