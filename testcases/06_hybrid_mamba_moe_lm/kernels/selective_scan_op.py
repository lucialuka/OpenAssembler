"""PyTorch autograd binding for fused_selective_scan_cuda with reference fallback."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import fused_selective_scan_cuda as _cuda_ext
except ImportError:
    _cuda_ext = None


class FusedSelectiveScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D_skip: torch.Tensor,
    ) -> torch.Tensor:
        out, h_cache = _cuda_ext.forward(
            u.contiguous().float(),
            delta.contiguous().float(),
            A.contiguous().float(),
            B.contiguous().float(),
            C.contiguous().float(),
            D_skip.contiguous().float(),
        )
        ctx.save_for_backward(u, delta, A, B, C, D_skip, h_cache)
        ctx.orig_dtype = u.dtype
        return out.to(u.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        u, delta, A, B, C, D_skip, h_cache = ctx.saved_tensors
        du, ddelta, dA, dB, dC, dD = _cuda_ext.backward(
            grad_out.contiguous().float(),
            u.contiguous().float(),
            delta.contiguous().float(),
            A.contiguous().float(),
            B.contiguous().float(),
            C.contiguous().float(),
            D_skip.contiguous().float(),
            h_cache,
        )
        dt = ctx.orig_dtype
        return du.to(dt), ddelta.to(dt), dA.to(dt), dB.to(dt), dC.to(dt), dD.to(dt)


def selective_scan_reference(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_skip: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunk-exact reference selective scan supporting stateful recurrent decoding.

    Args:
        u: [B, D, L]
        delta: [B, D, L]
        A: [D, N]
        B: [B, N, L]
        C: [B, N, L]
        D_skip: [D]
        init_state: optional [B, D, N] recurrent state for step-by-step inference
    """
    bsz, dim, seq_len = u.shape
    state_dim = A.shape[1]
    h = (
        init_state.float()
        if init_state is not None
        else torch.zeros((bsz, dim, state_dim), device=u.device, dtype=torch.float32)
    )

    u_f = u.float()
    dt_f = delta.float()
    a_f = A.float()
    b_f = B.float()
    c_f = C.float()

    outputs = []
    for t in range(seq_len):
        dt_t = dt_f[:, :, t].unsqueeze(-1)  # [B, D, 1]
        decay = torch.exp(dt_t * a_f.unsqueeze(0))  # [B, D, N]
        drive = dt_t * b_f[:, :, t].unsqueeze(1) * u_f[:, :, t].unsqueeze(-1)
        h = decay * h + drive
        y_t = torch.einsum("bdn,bn->bd", h, c_f[:, :, t]) + D_skip.float() * u_f[:, :, t]
        outputs.append(y_t)

    y = torch.stack(outputs, dim=-1).to(u.dtype)
    return y, h.to(u.dtype)


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_skip: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
    use_cuda_kernel: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if use_cuda_kernel and _cuda_ext is not None and u.is_cuda and init_state is None:
        out = FusedSelectiveScanFn.apply(u, delta, A, B, C, D_skip)
        return out, None
    return selective_scan_reference(u, delta, A, B, C, D_skip, init_state=init_state)
