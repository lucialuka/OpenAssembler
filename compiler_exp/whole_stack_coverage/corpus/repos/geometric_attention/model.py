"""Point aggregation by softmax of pairwise squared Euclidean distances."""
import torch
from torch import nn

def squared_distance(points):
    difference = points[:, None, :] - points[None, :, :]
    return (difference * difference).sum(-1)

class Model(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.project = nn.Linear(width, width)
        self.output = nn.Linear(width, 3)

    def forward(self, points, features):
        affinity = torch.softmax(-squared_distance(points), -1)
        return self.output(affinity @ torch.relu(self.project(features)))

def create_model(config):
    return Model(config['width'])

def example_inputs(config, generator):
    return (torch.randn(config['points'], config['dimensions'], generator=generator) * 0.25,
            torch.randn(config['points'], config['width'], generator=generator) * 0.25)
