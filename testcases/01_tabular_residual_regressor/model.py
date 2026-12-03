"""Residual MLP regressor for tabular data (16 numeric features -> 1 target).

This file is the *model contract* OpenAssembler reads:

* ``create_model()`` takes no required arguments and returns a CPU ``torch.nn.Module``
  whose parameters are float32 (``[model] factory`` in ``openassembler.toml``);
* ``forward`` uses only operations OpenAssembler can lower (Linear, LayerNorm, tanh-GELU,
  addition) with shapes that never depend on the data;
* importing this file has no side effects beyond defining things (no downloads, no CUDA).
"""
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = 16
HIDDEN = 64
BATCH = 32


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)

    def forward(self, x):
        # Same math as kernels/activations.py::bias_gelu, spelled with supported torch ops.
        return x + self.down(F.gelu(self.up(self.norm(x)), approximate="tanh"))


class TabularRegressor(nn.Module):
    def __init__(self, features=FEATURES, hidden=HIDDEN, blocks=2):
        super().__init__()
        self.embed = nn.Linear(features, hidden)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden) for _ in range(blocks)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.head(self.blocks(self.embed(x)))


def create_model():
    return TabularRegressor()


# Documentation of the shape the build uses; the authoritative copy is input_shapes in
# openassembler.toml. (OpenAssembler also reads this name when it has to guess.)
example_inputs = (torch.randn(BATCH, FEATURES),)
