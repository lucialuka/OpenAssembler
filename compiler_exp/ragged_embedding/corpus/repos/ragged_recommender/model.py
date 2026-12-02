"""Mean embedding-bag recommender; no fixed padding or replaced scatter semantics."""
import torch
from torch import nn
from torch.nn import functional as F

class Model(nn.Module):
    def __init__(self, vocab=2048, width=48):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab, width, mode='mean', include_last_offset=True)
        self.hidden = nn.Linear(width, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, indices, offsets):
        return self.output(F.relu(self.hidden(self.embedding(indices, offsets))))

def create_model(config):
    return Model(config['vocab'], config['width'])

def example_inputs(config, generator):
    lengths = torch.randint(1, config['max_length'] + 1, (config['bags'],), generator=generator)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    indices = torch.randint(config['vocab'], (int(offsets[-1]),), generator=generator)
    indices[::3] = 7
    return indices, offsets
