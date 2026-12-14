from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.w2(self.act(self.w1(x)) * self.w3(x))


class GQAAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)

    def forward(self, x):
        B, T, _ = x.size()
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        y = y.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(y)


class DualAttnTransformer(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        if cfg is None:
            cfg = SimpleNamespace(dim=32, num_heads=4, num_kv_heads=2, hidden=64)
        self.norm1 = nn.RMSNorm(cfg.dim)
        self.mha = nn.MultiheadAttention(cfg.dim, cfg.num_heads, batch_first=True)
        self.norm2 = nn.RMSNorm(cfg.dim)
        self.gqa = GQAAttention(cfg.dim, cfg.num_heads, cfg.num_kv_heads)
        self.norm3 = nn.RMSNorm(cfg.dim)
        self.ffn = SwiGLUBlock(cfg.dim, cfg.hidden)
        self.head = nn.Linear(cfg.dim, 8)

    def forward(self, x):
        h = self.norm1(x)
        mha_out, _ = self.mha(h, h, h, need_weights=False)
        gqa_out = self.gqa(self.norm2(x))
        stacked = torch.stack([mha_out, gqa_out], dim=0).mean(dim=0)
        x = x + stacked
        x = x + self.ffn(self.norm3(x))
        return self.head(x)
