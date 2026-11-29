"""Packed SwiGLU forecast head; split views and SiLU are intentional semantics."""
import torch
from torch import nn
from torch.nn import functional as F

def swiglu(packed):
    gate, value = packed.chunk(2, dim=-1)
    return F.silu(gate) * value

class Model(nn.Module):
    def __init__(self, width=64, hidden=160, outputs=8):
        super().__init__()
        self.project = nn.Linear(width, 2 * hidden)
        self.output = nn.Linear(hidden, outputs)

    def forward(self, x):
        return self.output(swiglu(self.project(x)))

def create_model(config):
    return Model(config['width'], config['hidden'], config['outputs'])

def example_inputs(config, generator):
    return (torch.randn(config['batch'], config['width'], generator=generator) * 0.25,)
