"""LLaMA-style causal decoder LM with RMSNorm, RoPE, GQA SDPA, and SwiGLU.

Zero-TOML OpenAssembler ML repository testcase:
- Embedding + nn.RMSNorm + Rotary Position Embedding (RoPE)
- Grouped-Query Causal Self-Attention (F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True))
- SwiGLU feed-forward network (bias=False throughout)
- Returns 3-D [batch, seq_len, vocab_size] logits for native 3-D cross-entropy loss
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LlamaConfig:
    vocab_size: int = 512
    seq_len: int = 32
    dim: int = 128
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    hidden_dim: int = 256
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, T, D] query/key tensors."""
    x_even, x_odd = x.chunk(2, dim=-1)
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.cat((rot_even, rot_odd), dim=-1)


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        if cfg.dim % cfg.n_heads != 0 or cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError("n_heads must divide dim and be divisible by n_kv_heads")
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        self.attn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.gate_proj = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.down_proj = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.size()
        h = self.attn_norm(x)
        q = self.q_proj(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(bsz, seq_len, dim))

        ff_in = self.ffn_norm(x)
        ff_out = self.down_proj(F.silu(self.gate_proj(ff_in)) * self.up_proj(ff_in))
        return x + ff_out


class LlamaMiniLM(nn.Module):
    def __init__(self, cfg: LlamaConfig | None = None):
        super().__init__()
        cfg = cfg or LlamaConfig()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([LlamaBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        head_dim = cfg.dim // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(cfg.seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("rope_cos", torch.cos(angles).reshape(1, 1, cfg.seq_len, head_dim // 2).contiguous())
        self.register_buffer("rope_sin", torch.sin(angles).reshape(1, 1, cfg.seq_len, head_dim // 2).contiguous())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm(x))
