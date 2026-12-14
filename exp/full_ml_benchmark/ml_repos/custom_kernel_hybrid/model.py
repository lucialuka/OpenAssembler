"""Hybrid ML repository calling Python @kernel and CUDA C custom ops in training.

Combines:
- @custom_op Python @kernel forward + atomic backward (`fused_bias_gelu` / `fused_bias_gelu_backward`)
- @custom_op CUDA C warp-shuffle RMSNorm (`rmsnorm_rows`) with derived backward
- Partial-TOML `[[model.custom_ops]]` CUDA C SwiGLU forward + backward (`swiglu_fwd` / `swiglu_bwd`)
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

try:
    from openassembler.ops import custom_op
except ImportError:
    def custom_op(*args, **kwargs):
        return lambda function: function


@dataclass
class HybridConfig:
    in_dim: int = 32
    hidden_dim: int = 64
    num_classes: int = 8


@custom_op(
    "kernels/custom_ops.cu:rmsnorm_rows",
    grid=lambda x, w: x.shape[0],
    block=32,
    args=lambda x, w, out: (x, w, out, x.shape[0], x.shape[1], 1e-5),
)
def rmsnorm_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * w


@custom_op(
    "kernels/fused_bias_gelu.py:fused_bias_gelu_backward",
    zero_outputs=True,
    args=lambda grad, x, bias, gx, gb: (grad, x, bias, gx, gb, x.shape[0], x.shape[1]),
)
def fused_bias_gelu_backward(grad: torch.Tensor, x: torch.Tensor, bias: torch.Tensor):
    v = x + bias
    t = torch.tanh(0.7978846 * (v + 0.044715 * v * v * v))
    d = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978846 * (1.0 + 3.0 * 0.044715 * v * v)
    gx = grad * d
    return gx, gx.sum(0)


@custom_op(
    "kernels/fused_bias_gelu.py:fused_bias_gelu",
    backward=fused_bias_gelu_backward,
    args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]),
)
def fused_bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.gelu(x + bias, approximate="tanh")


def swiglu_backward(grad: torch.Tensor, gate: torch.Tensor, up: torch.Tensor):
    sig = torch.sigmoid(gate)
    silu = gate * sig
    dsilu = sig * (1.0 + gate * (1.0 - sig))
    return grad * up * dsilu, grad * silu


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


class HybridCustomNet(nn.Module):
    def __init__(self, cfg: HybridConfig | None = None):
        super().__init__()
        cfg = cfg or HybridConfig()
        self.in_proj = nn.Linear(cfg.in_dim, cfg.hidden_dim, bias=False)
        self.rms_w = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.act_bias = nn.Parameter(torch.zeros(cfg.hidden_dim))
        self.gate_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.head = nn.Linear(cfg.hidden_dim, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = rmsnorm_rows(self.in_proj(x), self.rms_w)
        h = fused_bias_gelu(h, self.act_bias)
        h = h + swiglu(self.gate_proj(h), self.up_proj(h))
        return self.head(h)
