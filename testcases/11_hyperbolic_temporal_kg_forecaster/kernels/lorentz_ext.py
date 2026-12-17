from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

_CUDA_EXT = None


def _get_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is None and torch.cuda.is_available():
        src = Path(__file__).parent / "lorentz_fused_ops.cu"
        try:
            _CUDA_EXT = load(
                name="lorentz_fused_ops_ext",
                sources=[str(src)],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=False,
            )
        except Exception:
            _CUDA_EXT = False
    return _CUDA_EXT if _CUDA_EXT else None


class LorentzPairwiseDistanceFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, curvature_abs: float) -> torch.Tensor:
        ext = _get_cuda_ext()
        ctx.curvature_abs = float(curvature_abs)
        if ext is not None and x.is_cuda and x.dtype == torch.float32:
            dist, inner = ext.lorentz_pairwise_dist_fwd(x, y, float(curvature_abs))
            ctx.save_for_backward(x, y, inner)
            ctx.used_cuda = True
            return dist

        # Exact PyTorch fallback for CPU / BF16 autocast compatibility
        x_f = x.float()
        y_f = y.float()
        time_term = -x_f[:, :1].unsqueeze(1) * y_f[:, :, :1]
        space_term = (x_f[:, 1:].unsqueeze(1) * y_f[:, :, 1:]).sum(dim=-1, keepdim=True)
        inner = (time_term + space_term).squeeze(-1)
        arg = (-curvature_abs * inner).clamp(min=1.0 + 1e-6, max=1e5)
        dist = torch.acosh(arg) / (curvature_abs ** 0.5)
        ctx.save_for_backward(x_f, y_f, inner)
        ctx.used_cuda = False
        return dist.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_dist: torch.Tensor):
        x, y, inner = ctx.saved_tensors
        c = ctx.curvature_abs
        if ctx.used_cuda:
            ext = _get_cuda_ext()
            gx, gy = ext.lorentz_pairwise_dist_bwd(grad_dist.float(), x, y, inner, c)
            return gx.to(grad_dist.dtype), gy.to(grad_dist.dtype), None

        arg = (-c * inner).clamp(min=1.0 + 1e-6, max=1e5)
        denom = torch.sqrt((arg * arg - 1.0).clamp(min=1e-6))
        scale = -grad_dist.float() * (c ** 0.5) / denom
        metric = torch.ones(x.shape[-1], device=x.device, dtype=torch.float32)
        metric[0] = -1.0
        gy = scale.unsqueeze(-1) * (x.unsqueeze(1) * metric)
        gx = (scale.unsqueeze(-1) * (y * metric)).sum(dim=1)
        return gx.to(grad_dist.dtype), gy.to(grad_dist.dtype), None


def lorentz_pairwise_distance(x: torch.Tensor, y: torch.Tensor, curvature_abs: float = 1.0) -> torch.Tensor:
    return LorentzPairwiseDistanceFn.apply(x, y, curvature_abs)


def exp_map_origin(v_space: torch.Tensor, curvature_abs: float = 1.0) -> torch.Tensor:
    """Projects spatial tangent vectors v in R^{D-1} onto hyperboloid H_K^{D-1}."""
    sqrt_c = curvature_abs ** 0.5
    norm = torch.linalg.norm(v_space, dim=-1, keepdim=True).clamp(min=1e-6, max=25.0)
    x0 = torch.cosh(sqrt_c * norm) / sqrt_c
    x_space = torch.sinh(sqrt_c * norm) * (v_space / (sqrt_c * norm))
    return torch.cat([x0, x_space], dim=-1)


def log_map_origin(x: torch.Tensor, curvature_abs: float = 1.0) -> torch.Tensor:
    """Projects hyperboloid points x in H_K^{D-1} back to spatial tangent space at origin."""
    sqrt_c = curvature_abs ** 0.5
    x0 = (sqrt_c * x[..., :1]).clamp(min=1.0 + 1e-6)
    x_space = x[..., 1:]
    dist = torch.acosh(x0) / sqrt_c
    space_norm = torch.linalg.norm(x_space, dim=-1, keepdim=True).clamp(min=1e-6)
    return dist * (x_space / space_norm)
