"""Small image regressor with energy pooling instead of max/average pooling."""
import torch
from torch import nn

def energy_pool(x):
    return (x * x).mean(dim=(-2, -1))

class Model(nn.Module):
    def __init__(self, channels=12):
        super().__init__()
        self.first = nn.Conv2d(3, channels, 3, padding=1)
        self.second = nn.Conv2d(channels, channels, 3, padding=1)
        self.head = nn.Linear(channels, 5)

    def forward(self, x):
        x = torch.relu(self.first(x))
        x = torch.relu(self.second(x))
        return self.head(energy_pool(x))

def create_model(config):
    return Model(config['channels'])

def example_inputs(config, generator):
    return (torch.randn(config['batch'], 3, config['height'], config['width'], generator=generator) * 0.25,)
