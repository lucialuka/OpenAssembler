"""Ordinary pre-norm token decoder, with unmodified vocabulary and RMSNorm."""
import torch
from torch import nn
from torch.nn import functional as F

class RMSNorm(nn.Module):
    def __init__(self, width, epsilon=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.epsilon) * self.weight

class Model(nn.Module):
    def __init__(self, width=96, heads=4, vocab=2048):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.embedding = nn.Embedding(vocab, width)
        self.norm = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens):
        x = self.embedding(tokens)
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, -1)
        q = q.reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
        k = k.reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
        v = v.reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attention = attention.transpose(1, 2).reshape(batch, length, width)
        return self.output(x + self.project(attention)).reshape(-1, self.output.out_features)

def create_model(config):
    return Model(config['width'], config['heads'], config['vocab'])

def example_inputs(config, generator):
    return (torch.randint(config['vocab'], (config['batch'], config['length']), generator=generator),)
