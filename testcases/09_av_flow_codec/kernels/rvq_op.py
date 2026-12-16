"""Residual Vector Quantizer (RVQ) with custom CUDA lookup and dead-code expiration."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import fused_rvq_lookup_cuda as _rvq_cuda
except ImportError:
    _rvq_cuda = None


class FusedVectorQuantizeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, codebook: torch.Tensor):
        quantized, indices, usage = _rvq_cuda.forward(
            z.contiguous().float(), codebook.contiguous().float()
        )
        ctx.save_for_backward(indices)
        ctx.num_codes = codebook.size(0)
        ctx.orig_dtype = z.dtype
        return quantized.to(z.dtype), indices, usage

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, _grad_idx, _grad_usage):
        (indices,) = ctx.saved_tensors
        # Straight-through estimator (STE) passes grad_q directly to encoder latent z
        grad_cb = _rvq_cuda.codebook_backward(
            grad_q.contiguous().float(), indices, ctx.num_codes
        )
        return grad_q, grad_cb.to(ctx.orig_dtype)


class ResidualVectorQuantizer(nn.Module):
    """Multi-stage Residual Vector Quantizer with EMA cluster tracking and dead-code reset."""

    def __init__(
        self,
        num_stages: int = 4,
        codebook_size: int = 1024,
        dim: int = 256,
        ema_decay: float = 0.99,
    ) -> None:
        super().__init__()
        self.num_stages = num_stages
        self.codebook_size = codebook_size
        self.dim = dim
        self.ema_decay = ema_decay

        self.codebooks = nn.ParameterList(
            [nn.Parameter(torch.randn(codebook_size, dim) * 0.05) for _ in range(num_stages)]
        )
        self.register_buffer("ema_usage", torch.ones(num_stages, codebook_size))

    def _quantize_stage(
        self, residual: torch.Tensor, stage: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = residual.reshape(-1, self.dim)
        cb = self.codebooks[stage]
        if _rvq_cuda is not None and flat.is_cuda:
            q_flat, indices, usage = FusedVectorQuantizeFn.apply(flat, cb)
        else:
            dists = torch.cdist(flat.float(), cb.float(), p=2)
            indices = torch.argmin(dists, dim=-1)
            q_raw = F.embedding(indices, cb)
            q_flat = flat + (q_raw - flat).detach()
            usage = torch.bincount(indices, minlength=self.codebook_size).int()

        if self.training:
            with torch.no_grad():
                self.ema_usage[stage].mul_(self.ema_decay).add_(usage.float(), alpha=1.0 - self.ema_decay)
                dead_mask = self.ema_usage[stage] < 1e-3
                if bool(dead_mask.any()) and flat.size(0) > 0:
                    n_dead = int(dead_mask.sum().item())
                    rand_pick = torch.randint(0, flat.size(0), (n_dead,), device=flat.device)
                    cb.data[dead_mask] = flat.detach()[rand_pick].to(cb.dtype)
                    self.ema_usage[stage][dead_mask] = 1.0

        return q_flat.view_as(residual), indices.view(residual.shape[:-1]), usage

    def forward(self, z: torch.Tensor) -> Dict[str, object]:
        # z: [B, T, D]
        residual = z
        quantized_sum = torch.zeros_like(z)
        all_indices: List[torch.Tensor] = []
        commit_loss = torch.zeros((), device=z.device, dtype=torch.float32)
        entropy_acc = torch.zeros((), device=z.device, dtype=torch.float32)

        for stage in range(self.num_stages):
            q_stage, idx_stage, usage = self._quantize_stage(residual, stage)
            commit_loss = commit_loss + F.mse_loss(residual, q_stage.detach())
            quantized_sum = quantized_sum + q_stage
            residual = residual - q_stage.detach()
            all_indices.append(idx_stage)

            probs = usage.float() / usage.float().sum().clamp(min=1.0)
            entropy = -(probs * torch.log(probs.clamp(min=1e-7))).sum()
            entropy_acc = entropy_acc + entropy

        return {
            "quantized": quantized_sum,
            "indices": torch.stack(all_indices, dim=1),  # [B, Stages, T]
            "commit_loss": commit_loss / self.num_stages,
            "codebook_entropy": entropy_acc / self.num_stages,
        }
