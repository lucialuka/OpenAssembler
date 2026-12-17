from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_MPS_EXT = None


def _get_mps_ext():
    global _MPS_EXT
    if _MPS_EXT is None and torch.cuda.is_available():
        src = Path(__file__).parent / "mps_bond_contract.cu"
        try:
            _MPS_EXT = load(name="mps_bond_contract_ext", sources=[str(src)], extra_cuda_cflags=["-O3"], verbose=False)
        except Exception:
            _MPS_EXT = False
    return _MPS_EXT if _MPS_EXT else None


class MPSTwoSiteContractFn(Function):
    @staticmethod
    def forward(ctx, a_left: torch.Tensor, a_right: torch.Tensor, u_gate: torch.Tensor) -> torch.Tensor:
        ext = _get_mps_ext()
        if ext is not None and a_left.is_cuda and a_left.dtype == torch.complex64:
            theta = ext.mps_two_site_contract_fwd(a_left, a_right, u_gate)
            ctx.save_for_backward(a_left, a_right, u_gate)
            ctx.used_cuda = True
            return theta

        ctx.used_cuda = False
        return torch.einsum("bslm,bkmr->bsklr", a_left, a_right).flatten(1, 2)

    @staticmethod
    def backward(ctx, grad_theta: torch.Tensor):
        if ctx.used_cuda:
            a_left, a_right, u_gate = ctx.saved_tensors
            ext = _get_mps_ext()
            g_left, g_right = ext.mps_two_site_contract_bwd(grad_theta, a_left, a_right, u_gate)
            raw_pair = torch.einsum("bslm,bkmr->bsklr", a_left, a_right).flatten(1, 2)
            g_u = torch.einsum("bolr,bilr->boi", grad_theta, raw_pair.conj())
            return g_left, g_right, g_u
        return None, None, None


def mps_two_site_gate_step(
    a_left: torch.Tensor,
    a_right: torch.Tensor,
    u_gate: torch.Tensor,
    max_bond: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Applies a 4x4 SU(4) two-qubit gate to adjacent MPS site tensors and performs
    differentiable SVD bond truncation back to bond dimension `max_bond`.
    Returns (new_a_left, new_a_right, singular_values).
    """
    b, _, chi, _ = a_left.shape
    if a_left.is_cuda and _get_mps_ext() is not None and a_left.dtype == torch.complex64:
        theta = MPSTwoSiteContractFn.apply(a_left, a_right, u_gate)  # [B, 4, chi, chi]
    else:
        pair = torch.einsum("bslm,bkmr->bsklr", a_left, a_right).reshape(b, 4, chi, chi)
        theta = torch.einsum("boi,bilr->bolr", u_gate, pair)

    # Reshape Theta[B, (s1', s2'), l, r] -> Mat[B, 2*chi, 2*chi] for bond SVD split
    theta_4d = theta.view(b, 2, 2, chi, chi).permute(0, 1, 3, 2, 4).reshape(b, 2 * chi, 2 * chi)
    u_svd, s_vals, vh_svd = torch.linalg.svd(theta_4d, full_matrices=False)
    k = min(max_bond, s_vals.shape[-1])
    u_k = u_svd[:, :, :k]
    s_k = s_vals[:, :k]
    vh_k = vh_svd[:, :k, :]

    # Normalize singular spectrum to maintain unit norm MPS state
    s_norm = s_k / torch.linalg.norm(s_k, dim=-1, keepdim=True).clamp(min=1e-6)
    sqrt_s = torch.sqrt(s_norm).to(a_left.dtype).unsqueeze(1)

    new_left = (u_k * sqrt_s).view(b, 2, chi, k)
    new_right = (sqrt_s.transpose(1, 2) * vh_k).view(b, k, 2, chi).permute(0, 2, 1, 3)

    # Pad if k < chi so uniform tensor shapes remain CUDA-graph compatible
    if k < chi:
        pad_l = torch.zeros((b, 2, chi, chi - k), device=a_left.device, dtype=a_left.dtype)
        pad_r = torch.zeros((b, 2, chi - k, chi), device=a_left.device, dtype=a_left.dtype)
        new_left = torch.cat([new_left, pad_l], dim=-1)
        new_right = torch.cat([new_right, pad_r], dim=-2)

    return new_left, new_right, s_norm


if HAS_TRITON:
    @triton.jit
    def _local_pauli_z_expectation_kernel(
        re_ptr,
        im_ptr,
        out_z_ptr,
        STRIDE_B,
        CHI2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < CHI2

        r0 = tl.load(re_ptr + b * STRIDE_B + offs, mask=mask, other=0.0)
        i0 = tl.load(im_ptr + b * STRIDE_B + offs, mask=mask, other=0.0)
        r1 = tl.load(re_ptr + b * STRIDE_B + CHI2 + offs, mask=mask, other=0.0)
        i1 = tl.load(im_ptr + b * STRIDE_B + CHI2 + offs, mask=mask, other=0.0)

        p0 = tl.sum(r0 * r0 + i0 * i0, axis=0)
        p1 = tl.sum(r1 * r1 + i1 * i1, axis=0)
        tl.store(out_z_ptr + b, (p0 - p1) / (p0 + p1 + 1e-6))


def local_pauli_expectations(site_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes local Bloch vector expectations (<X>, <Y>, <Z>) from MPS site tensor [B, 2, chi, chi]."""
    a0 = site_tensor[:, 0]
    a1 = site_tensor[:, 1]
    p0 = (a0.real ** 2 + a0.imag ** 2).sum(dim=(-1, -2))
    p1 = (a1.real ** 2 + a1.imag ** 2).sum(dim=(-1, -2))
    norm = (p0 + p1).clamp(min=1e-6)
    cross = (a0.conj() * a1).sum(dim=(-1, -2))
    exp_x = (2.0 * cross.real) / norm
    exp_y = (2.0 * cross.imag) / norm
    exp_z = (p0 - p1) / norm
    return exp_x, exp_y, exp_z
