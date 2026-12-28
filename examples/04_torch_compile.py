"""Is torch.compile safe and worth it for your model? Run: python examples/04_torch_compile.py

On an Apple GPU with torch 2.10 this small CNN compiles without any error and returns the right loss, but the gradient
of one bias is 8 times too large, so it is rejected. With torch 2.16 it is correct.
"""
import torch
import torch.nn as nn

from maclerate import tune

torch.manual_seed(0)
model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                      nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4))
x = torch.randn(128, 1, 16, 16)
y = (x[:, 0, :8].mean((1, 2)) > 0).long()


def loss_fn(m, batch):
    images, labels = batch
    return nn.functional.cross_entropy(m(images), labels)


print(tune(model, loss_fn, [(x, y)], precisions=("fp32",), try_compile=True))
