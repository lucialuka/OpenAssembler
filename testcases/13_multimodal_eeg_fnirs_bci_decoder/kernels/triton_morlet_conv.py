from __future__ import annotations

from pathlib import Path
import math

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

_SPD_EXT = None


def _get_spd_ext():
    global _SPD_EXT
    if _SPD_EXT is None and torch.cuda.is_available():
        src = Path(__file__).parent / "spd_logm_eigh.cu"
        try:
            _SPD_EXT = load(name="spd_logm_eigh_ext", sources=[str(src)], extra_cuda_cflags=["-O3"], verbose=False)
        except Exception:
            _SPD_EXT = False
    return _SPD_EXT if _SPD_EXT else None


class BatchedSPDLogmFn(Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor) -> torch.Tensor:
        ext = _get_spd_ext()
        if ext is not None and a.is_cuda and a.shape[-1] <= 48:
            log_a, v, evals = ext.batched_spd_logm_fwd(a.float(), 6)
            ctx.save_for_backward(v, evals)
            ctx.used_cuda = True
            return log_a.to(a.dtype)

        evals, v = torch.linalg.eigh(a.float())
        evals = evals.clamp(min=1e-5)
        log_a = v @ torch.diag_embed(torch.log(evals)) @ v.transpose(-1, -2)
        ctx.save_for_backward(v, evals)
        ctx.used_cuda = False
        return log_a.to(a.dtype)

    @staticmethod
    def backward(ctx, grad_log_a: torch.Tensor):
        v, evals = ctx.saved_tensors
        if ctx.used_cuda:
            ext = _get_spd_ext()
            ga = ext.batched_spd_logm_bwd(grad_log_a.float(), v, evals)
            return ga.to(grad_log_a.dtype)

        sym_g = 0.5 * (grad_log_a.float() + grad_log_a.float().transpose(-1, -2))
        m = v.transpose(-1, -2) @ sym_g @ v
        li = evals.unsqueeze(-1)
        lj = evals.unsqueeze(-2)
        diff = li - lj
        k_mat = torch.where(diff.abs() < 1e-5, 1.0 / li, (torch.log(li) - torch.log(lj)) / diff.clamp(min=1e-5))
        grad_a = v @ (m * k_mat) @ v.transpose(-1, -2)
        return grad_a.to(grad_log_a.dtype)


def spd_logm(a: torch.Tensor) -> torch.Tensor:
    return BatchedSPDLogmFn.apply(a)


if HAS_TRITON:
    @triton.jit
    def _morlet_power_kernel(
        x_ptr,
        re_k_ptr,
        im_k_ptr,
        out_ptr,
        T,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_bc = tl.program_id(0)
        pid_f = tl.program_id(1)
        pid_t = tl.program_id(2)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T
        acc_re = tl.zeros([BLOCK_T], dtype=tl.float32)
        acc_im = tl.zeros([BLOCK_T], dtype=tl.float32)

        half_k = K // 2
        for j in range(K):
            t_idx = offs_t + j - half_k
            valid = mask_t & (t_idx >= 0) & (t_idx < T)
            x_val = tl.load(x_ptr + pid_bc * T + t_idx, mask=valid, other=0.0)
            kr = tl.load(re_k_ptr + pid_f * K + j)
            ki = tl.load(im_k_ptr + pid_f * K + j)
            acc_re += x_val * kr
            acc_im += x_val * ki

        power = tl.sqrt(acc_re * acc_re + acc_im * acc_im + 1e-6)
        tl.store(out_ptr + (pid_bc * tl.num_programs(1) + pid_f) * T + offs_t, power, mask=mask_t)


def fused_morlet_envelope(x: torch.Tensor, freqs: torch.Tensor, sigmas: torch.Tensor, kernel_size: int = 65) -> torch.Tensor:
    """
    Computes complex Morlet wavelet analytic amplitude envelope |x * psi_f(t)|.
    x: [B, C, T], freqs: [F], sigmas: [F] -> out: [B, C, F, T]
    """
    b, c, t = x.shape
    f_num = freqs.shape[0]
    grid = torch.linspace(-1.0, 1.0, kernel_size, device=x.device, dtype=x.dtype).unsqueeze(0)
    gauss = torch.exp(-0.5 * (grid / sigmas.unsqueeze(1).clamp(min=0.05)) ** 2)
    phase = 2.0 * math.pi * freqs.unsqueeze(1) * grid
    re_k = gauss * torch.cos(phase)
    im_k = gauss * torch.sin(phase)

    if HAS_TRITON and x.is_cuda and not x.requires_grad:
        x_flat = x.contiguous().view(b * c, t).float()
        out = torch.empty((b * c, f_num, t), device=x.device, dtype=torch.float32)
        grid_launch = (b * c, f_num, triton.cdiv(t, 128))
        _morlet_power_kernel[grid_launch](x_flat, re_k.float(), im_k.float(), out, t, K=kernel_size, BLOCK_T=128)
        return out.view(b, c, f_num, t).to(x.dtype)

    # Differentiable PyTorch fallback using grouped 1D convolutions
    x_bc = x.reshape(b * c, 1, t)
    re_out = F.conv1d(x_bc, re_k.unsqueeze(1), padding=kernel_size // 2)
    im_out = F.conv1d(x_bc, im_k.unsqueeze(1), padding=kernel_size // 2)
    return torch.sqrt(re_out * re_out + im_out * im_out + 1e-6).view(b, c, f_num, t)
