from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.cpp_extension import load

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_SAR_EXT = None


def _get_sar_ext():
    global _SAR_EXT
    if _SAR_EXT is None and torch.cuda.is_available():
        src = Path(__file__).parent / "complex_sar_deform_attn.cu"
        try:
            _SAR_EXT = load(name="complex_sar_deform_attn_ext", sources=[str(src)], extra_cuda_cflags=["-O3"], verbose=False)
        except Exception:
            _SAR_EXT = False
    return _SAR_EXT if _SAR_EXT else None


class ComplexDeformAttnFn(Function):
    @staticmethod
    def forward(ctx, f_re, f_im, offsets, a_re, a_im):
        ext = _get_sar_ext()
        if ext is not None and f_re.is_cuda:
            o_re, o_im = ext.complex_deform_attn_fwd(f_re.float(), f_im.float(), offsets.float(), a_re.float(), a_im.float())
            ctx.save_for_backward(offsets.float(), a_re.float(), a_im.float())
            ctx.used_cuda = True
            return o_re.to(f_re.dtype), o_im.to(f_im.dtype)
        ctx.used_cuda = False
        return f_re, f_im

    @staticmethod
    def backward(ctx, grad_o_re, grad_o_im):
        if ctx.used_cuda:
            offsets, a_re, a_im = ctx.saved_tensors
            ext = _get_sar_ext()
            gf_re, gf_im = ext.complex_deform_attn_bwd(grad_o_re.float(), grad_o_im.float(), offsets, a_re, a_im)
            return gf_re.to(grad_o_re.dtype), gf_im.to(grad_o_im.dtype), None, None, None
        return grad_o_re, grad_o_im, None, None, None


def complex_deformable_attention(
    f_re: torch.Tensor,
    f_im: torch.Tensor,
    offsets: torch.Tensor,
    a_re: torch.Tensor,
    a_im: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if f_re.is_cuda and _get_sar_ext() is not None:
        return ComplexDeformAttnFn.apply(f_re, f_im, offsets, a_re, a_im)

    # Differentiable PyTorch bilinear fallback preserving complex multiplication
    b, c, h, w = f_re.shape
    p_pts = a_re.shape[1]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=f_re.device, dtype=f_re.dtype),
        torch.arange(w, device=f_re.device, dtype=f_re.dtype),
        indexing="ij",
    )
    acc_r = torch.zeros_like(f_re)
    acc_i = torch.zeros_like(f_im)
    for p in range(p_pts):
        gx = ((xx.unsqueeze(0) + offsets[:, p, 0]) / max(w - 1, 1)) * 2.0 - 1.0
        gy = ((yy.unsqueeze(0) + offsets[:, p, 1]) / max(h - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)
        sr = F.grid_sample(f_re, grid, align_corners=True, padding_mode="zeros")
        si = F.grid_sample(f_im, grid, align_corners=True, padding_mode="zeros")
        wr = a_re[:, p : p + 1]
        wi = a_im[:, p : p + 1]
        acc_r = acc_r + (wr * sr - wi * si)
        acc_i = acc_i + (wr * si + wi * sr)
    return acc_r, acc_i


if HAS_TRITON:
    @triton.jit
    def _spectral_angle_mapper_kernel(
        pred_ptr,
        tgt_ptr,
        sam_out_ptr,
        C,
        HW,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        offs_c = tl.arange(0, BLOCK_C)
        mask = offs_c < C

        base = pid_b * C * HW + offs_c * HW + pid_hw
        p = tl.load(pred_ptr + base, mask=mask, other=0.0)
        t = tl.load(tgt_ptr + base, mask=mask, other=0.0)

        dot = tl.sum(p * t, axis=0)
        np = tl.sqrt(tl.sum(p * p, axis=0) + 1e-8)
        nt = tl.sqrt(tl.sum(t * t, axis=0) + 1e-8)
        cos_sim = tl.minimum(tl.maximum(dot / (np * nt), -0.9999), 0.9999)
        tl.store(sam_out_ptr + pid_b * HW + pid_hw, tl.math.acos(cos_sim))


def spectral_angle_mapper(pred_hsi: torch.Tensor, target_hsi: torch.Tensor) -> torch.Tensor:
    """Computes pixel-wise Spectral Angle Mapper (SAM) in radians across C spectral bands."""
    b, c, h, w = pred_hsi.shape
    if HAS_TRITON and pred_hsi.is_cuda and not pred_hsi.requires_grad and c <= 256:
        out = torch.empty((b, h * w), device=pred_hsi.device, dtype=torch.float32)
        block_c = triton.next_power_of_2(c)
        _spectral_angle_mapper_kernel[(b, h * w)](pred_hsi.float().contiguous(), target_hsi.float().contiguous(), out, c, h * w, BLOCK_C=block_c)
        return out.view(b, h, w)

    dot = (pred_hsi * target_hsi).sum(dim=1)
    norms = (torch.linalg.norm(pred_hsi, dim=1) * torch.linalg.norm(target_hsi, dim=1)).clamp(min=1e-6)
    return torch.acos((dot / norms).clamp(-0.9995, 0.9995))
