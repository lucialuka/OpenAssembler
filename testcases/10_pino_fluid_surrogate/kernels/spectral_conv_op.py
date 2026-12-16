"""PyTorch autograd wrapper for fused complex 3D Fourier spectral convolution."""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import fused_spectral_conv3d_cuda as _spec_cuda
except ImportError:
    _spec_cuda = None


class FusedComplexContractFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_real: torch.Tensor, w_real: torch.Tensor) -> torch.Tensor:
        out_real = _spec_cuda.forward(x_real.contiguous().float(), w_real.contiguous().float())
        ctx.save_for_backward(x_real, w_real)
        return out_real

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_real, w_real = ctx.saved_tensors
        gx, gw = _spec_cuda.backward(
            grad_out.contiguous().float(),
            x_real.contiguous().float(),
            w_real.contiguous().float(),
        )
        return gx, gw


def complex_mode_contract(x_complex: torch.Tensor, w_real: torch.Tensor) -> torch.Tensor:
    """Contracts [B, C_in, Mx, My, Mz] complex modes with [C_in, C_out, Mx, My, Mz, 2] weights."""
    bsz, c_in, mx, my, mz = x_complex.shape
    c_out = w_real.size(1)
    m_total = mx * my * mz

    if _spec_cuda is not None and x_complex.is_cuda:
        x_r = torch.view_as_real(x_complex.cfloat()).reshape(bsz, c_in, m_total, 2)
        w_r = w_real.reshape(c_in, c_out, m_total, 2)
        out_r = FusedComplexContractFn.apply(x_r, w_r)
        return torch.view_as_complex(out_r.reshape(bsz, c_out, mx, my, mz, 2).contiguous())

    w_complex = torch.view_as_complex(w_real.float().contiguous())
    return torch.einsum("bixyz,ioxyz->boxyz", x_complex.cfloat(), w_complex)


class SpectralConv3d(nn.Module):
    """3D Fourier Neural Operator layer contracting positive and negative low-frequency octants."""

    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_y: int, modes_z: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mx = modes_x
        self.my = modes_y
        self.mz = modes_z

        scale = 1.0 / (in_channels * out_channels)
        # 4 Fourier octants covering +/- kx and +/- ky with rfftn non-negative kz
        self.weights = nn.ParameterList(
            [
                nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_x, modes_y, modes_z, 2))
                for _ in range(4)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, nx, ny, nz = x.shape
        x_ft = torch.fft.rfftn(x.float(), dim=(-3, -2, -1))
        out_ft = torch.zeros(
            (bsz, self.out_channels, nx, ny, nz // 2 + 1),
            dtype=torch.cfloat,
            device=x.device,
        )

        mx, my, mz = self.mx, self.my, self.mz
        out_ft[:, :, :mx, :my, :mz] = complex_mode_contract(x_ft[:, :, :mx, :my, :mz], self.weights[0])
        out_ft[:, :, -mx:, :my, :mz] = complex_mode_contract(x_ft[:, :, -mx:, :my, :mz], self.weights[1])
        out_ft[:, :, :mx, -my:, :mz] = complex_mode_contract(x_ft[:, :, :mx, -my:, :mz], self.weights[2])
        out_ft[:, :, -mx:, -my:, :mz] = complex_mode_contract(x_ft[:, :, -mx:, -my:, :mz], self.weights[3])

        return torch.fft.irfftn(out_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).to(x.dtype)
