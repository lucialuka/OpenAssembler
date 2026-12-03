"""Tiny decoder-only language model: token ids -> next-token logits.

The model contract OpenAssembler reads (see openassembler.toml):

* the only input is an int64 token tensor of fixed shape ``[BATCH, SEQ]``;
* ``forward`` uses supported operations only (Embedding, LayerNorm, Linear, tanh-GELU,
  ``scaled_dot_product_attention`` with ``is_causal=True``, reshape/permute/chunk);
* the result is flattened to ``[BATCH * SEQ, VOCAB]`` logits for ``loss = "cross_entropy"``.

``kernels/`` holds hand-written GPU kernels for RMSNorm, rotary embeddings, a causal softmax
and SwiGLU. OpenAssembler compiles them next to the model but does not splice them into it:
this ``forward`` is written with ordinary PyTorch operations.
"""
import torch
from torch import nn
from torch.nn import functional as F

VOCAB, DIM, HEADS, SEQ, BATCH, LAYERS = 64, 32, 2, 16, 4, 2
HEAD_DIM = DIM // HEADS


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM)
        # No bias on qkv: a bias on the keys has an exactly-zero gradient (softmax ignores a
        # constant shift), and Adam turns that numerical noise into random parameter updates.
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.proj = nn.Linear(DIM, DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.up = nn.Linear(DIM, 4 * DIM)
        self.down = nn.Linear(4 * DIM, DIM)

    def forward(self, x):
        q, k, v = torch.chunk(self.qkv(self.norm1(x)), 3, dim=-1)
        q = q.reshape(BATCH, SEQ, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        k = k.reshape(BATCH, SEQ, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        v = v.reshape(BATCH, SEQ, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.permute(0, 2, 1, 3).reshape(BATCH, SEQ, DIM))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, DIM)
        self.positions = nn.Parameter(torch.zeros(SEQ, DIM))
        self.layers = nn.Sequential(*[DecoderLayer() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)

    def forward(self, token_ids):
        x = self.tokens(token_ids) + self.positions
        return self.head(self.norm(self.layers(x))).reshape(-1, VOCAB)


def create_model():
    torch.manual_seed(0)
    model = TinyLM()
    nn.init.normal_(model.positions, std=0.02)
    return model


example_inputs = (torch.randint(0, VOCAB, (BATCH, SEQ)),)
