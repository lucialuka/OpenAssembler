"""Residual tabular regression; ordinary Torch reference with no OA dependency."""
import torch
from torch import nn

def residual_relu(x, residual):
    return torch.relu(x + residual)

class Model(nn.Module):
    def __init__(self, width=96, hidden=192):
        super().__init__()
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)
        self.head = nn.Linear(width, 7)

    def forward(self, x):
        return self.head(residual_relu(self.down(torch.relu(self.up(x))), x))

def create_model(config):
    return Model(config['width'], config['hidden'])

def example_inputs(config, generator):
    return (torch.randn(config['batch'], config['width'], generator=generator) * 0.25,)
