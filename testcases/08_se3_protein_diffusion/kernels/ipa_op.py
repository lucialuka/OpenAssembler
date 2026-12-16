"""SE(3) rigid geometry utilities and fused Invariant Point Attention Python operator."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

try:
    import fused_ipa_attention_cuda as _ipa_cuda
except ImportError:
    _ipa_cuda = None


def quat_to_rot_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Converts normalized quaternion [..., 4] (w, x, y, z) to SO(3) rotation matrix [..., 3, 3]."""
    q = F.normalize(quat, dim=-1)
    w, x, y, z = q.unbind(-1)
    row0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1)
    row1 = torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1)
    row2 = torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def apply_rigid(rots: torch.Tensor, trans: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Applies rigid transform (R, t) to local points [B, N, ..., 3]."""
    orig = pts.shape
    pts_flat = pts.reshape(orig[0], orig[1], -1, 3)
    global_pts = torch.einsum("bnij,bnpj->bnpi", rots, pts_flat) + trans.unsqueeze(2)
    return global_pts.view(orig)


def invert_apply_rigid(rots: torch.Tensor, trans: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Applies inverse rigid transform R^T (x - t) to global points [B, N, ..., 3]."""
    orig = pts.shape
    pts_flat = pts.reshape(orig[0], orig[1], -1, 3) - trans.unsqueeze(2)
    local_pts = torch.einsum("bnji,bnpj->bnpi", rots, pts_flat)
    return local_pts.view(orig)


def fused_ipa_attention(
    q_scalar: torch.Tensor,
    k_scalar: torch.Tensor,
    v_scalar: torch.Tensor,
    q_pts: torch.Tensor,
    k_pts: torch.Tensor,
    v_pts: torch.Tensor,
    pair_bias: torch.Tensor,
    head_gamma: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes fused CUDA IPA during inference/no-grad and differentiable PyTorch fallback during training."""
    if _ipa_cuda is not None and q_scalar.is_cuda and not torch.is_grad_enabled():
        out_s, out_p = _ipa_cuda.forward(
            q_scalar.contiguous().float(),
            k_scalar.contiguous().float(),
            v_scalar.contiguous().float(),
            q_pts.contiguous().float(),
            k_pts.contiguous().float(),
            v_pts.contiguous().float(),
            pair_bias.contiguous().float(),
            head_gamma.contiguous().float(),
            mask.contiguous().float(),
        )
        return out_s.to(q_scalar.dtype), out_p.to(v_pts.dtype)

    w_l = 1.0 / math.sqrt(3.0)
    d = q_scalar.size(-1)
    p = q_pts.size(3)
    scalar_logits = torch.einsum("bhid,bhjd->bhij", q_scalar, k_scalar) * (w_l / math.sqrt(d))

    # 3D squared distance across query/key point clouds
    diff = q_pts.unsqueeze(3) - k_pts.unsqueeze(2)  # [B, H, N, N, P, 3]
    dist_sq = (diff * diff).sum(dim=(-1, -2))  # [B, H, N, N]
    gamma = head_gamma.view(1, -1, 1, 1)
    pt_logits = -0.5 * w_l * gamma * math.sqrt(2.0 / (9.0 * p)) * dist_sq

    logits = scalar_logits + w_l * pair_bias + pt_logits
    key_mask = (mask[:, None, None, :] < 0.5)
    logits = logits.masked_fill(key_mask, -1e9)
    attn = F.softmax(logits, dim=-1) * mask[:, None, :, None]

    out_scalar = torch.einsum("bhij,bhjd->bhid", attn, v_scalar)
    out_pts = torch.einsum("bhij,bhjpc->bhipc", attn, v_pts)
    return out_scalar, out_pts
