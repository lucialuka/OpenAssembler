from __future__ import annotations

from pathlib import Path

import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_LOB_EXT = None


def _get_lob_ext():
    global _LOB_EXT
    if _LOB_EXT is None and torch.cuda.is_available():
        src = Path(__file__).parent / "lob_event_scan.cu"
        try:
            _LOB_EXT = load(name="lob_event_scan_ext", sources=[str(src)], extra_cuda_cflags=["-O3"], verbose=False)
        except Exception:
            _LOB_EXT = False
    return _LOB_EXT if _LOB_EXT else None


class LOBHawkesScanFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dt: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        ext = _get_lob_ext()
        if ext is not None and x.is_cuda:
            h_out = ext.lob_hawkes_scan_fwd(x.float(), dt.float(), beta.float())
            ctx.save_for_backward(h_out, dt.float(), beta.float())
            ctx.used_cuda = True
            return h_out.to(x.dtype)

        ctx.used_cuda = False
        b, t_len, c = x.shape
        h = torch.zeros_like(x)
        state = torch.zeros((b, c), device=x.device, dtype=x.dtype)
        for t in range(t_len):
            decay = torch.exp(-dt[:, t : t + 1] * beta.unsqueeze(0))
            state = decay * state + x[:, t]
            h[:, t] = state
        ctx.save_for_backward(h, dt, beta)
        return h

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        h_out, dt, beta = ctx.saved_tensors
        if ctx.used_cuda:
            ext = _get_lob_ext()
            gx, gbeta = ext.lob_hawkes_scan_bwd(grad_h.float(), h_out, dt, beta)
            return gx.to(grad_h.dtype), None, gbeta.to(beta.dtype)

        b, t_len, c = h_out.shape
        gx = torch.empty_like(h_out)
        gbeta = torch.zeros_like(beta)
        adj = torch.zeros((b, c), device=h_out.device, dtype=h_out.dtype)
        for t in range(t_len - 1, -1, -1):
            adj = adj + grad_h[:, t]
            gx[:, t] = adj
            if t > 0:
                decay = torch.exp(-dt[:, t : t + 1] * beta.unsqueeze(0))
                gbeta = gbeta + (adj * (-dt[:, t : t + 1] * decay * h_out[:, t - 1])).sum(dim=0)
                adj = adj * decay
        return gx, None, gbeta


def lob_hawkes_scan(x: torch.Tensor, dt: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return LOBHawkesScanFn.apply(x, dt, beta)


if HAS_TRITON:
    @triton.jit
    def _milstein_sde_step_kernel(
        z_ptr,
        drift_ptr,
        diff_ptr,
        diff_prime_ptr,
        dW_ptr,
        z_next_ptr,
        dt,
        N_ELEMS,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMS

        z = tl.load(z_ptr + offs, mask=mask, other=0.0)
        mu = tl.load(drift_ptr + offs, mask=mask, other=0.0)
        sig = tl.load(diff_ptr + offs, mask=mask, other=0.0)
        dsig = tl.load(diff_prime_ptr + offs, mask=mask, other=0.0)
        dw = tl.load(dW_ptr + offs, mask=mask, other=0.0)

        # Milstein strong-order-1.0 SDE update: z + mu*dt + sig*dW + 0.5*sig*sig'*(dW^2 - dt)
        z_next = z + mu * dt + sig * dw + 0.5 * sig * dsig * (dw * dw - dt)
        tl.store(z_next_ptr + offs, z_next, mask=mask)


def fused_milstein_step(
    z: torch.Tensor,
    drift: torch.Tensor,
    diffusion: torch.Tensor,
    diffusion_prime: torch.Tensor,
    dW: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    if HAS_TRITON and z.is_cuda and not z.requires_grad:
        out = torch.empty_like(z)
        n = z.numel()
        _milstein_sde_step_kernel[(triton.cdiv(n, 256),)](
            z.contiguous(), drift.contiguous(), diffusion.contiguous(), diffusion_prime.contiguous(), dW.contiguous(), out, dt, n, BLOCK=256
        )
        return out
    return z + drift * dt + diffusion * dW + 0.5 * diffusion * diffusion_prime * (dW * dW - dt)
