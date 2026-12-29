"""Check this Mac, and one model, for training steps that are silently wrong.

The model is a common fine-tuning setup: a frozen body with a new LayerNorm and head. On torch 2.10 (M3 Pro) its loss is
right and the gradients of the new LayerNorm are wrong.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from maclerate import doctor

body = nn.Sequential(nn.Linear(32, 64), nn.GELU()).requires_grad_(False)
model = nn.Sequential(body, nn.LayerNorm(64), nn.Linear(64, 5))
batch = torch.randn(256, 32), torch.randint(5, (256,))


def loss_fn(m, b):
    return F.cross_entropy(m(b[0]), b[1])


print(doctor(model, loss_fn, batch))
