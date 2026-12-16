"""Custom Physics-Informed Losses: Relative L2 + Spectral Sobolev H1 + 3D Navier-Stokes Residuals."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def spectral_derivatives_3d(field: torch.Tensor, dx: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact periodic spatial gradients (df/dx, df/dy, df/dz) via 3D FFT."""
    nx, ny, nz = field.shape[-3:]
    kx = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=dx, device=field.device).view(1, 1, nx, 1, 1)
    ky = 2.0 * torch.pi * torch.fft.fftfreq(ny, d=dx, device=field.device).view(1, 1, 1, ny, 1)
    kz = 2.0 * torch.pi * torch.fft.rfftfreq(nz, d=dx, device=field.device).view(1, 1, 1, 1, -1)

    ft = torch.fft.rfftn(field.float(), dim=(-3, -2, -1))
    df_dx = torch.fft.irfftn(1j * kx * ft, s=(nx, ny, nz), dim=(-3, -2, -1))
    df_dy = torch.fft.irfftn(1j * ky * ft, s=(nx, ny, nz), dim=(-3, -2, -1))
    df_dz = torch.fft.irfftn(1j * kz * ft, s=(nx, ny, nz), dim=(-3, -2, -1))
    return df_dx, df_dy, df_dz


def helmholtz_divergence_projection(field: torch.Tensor, dx: float) -> torch.Tensor:
    """Projects 3D velocity components [B, 5, Nx, Ny, Nz] onto divergence-free manifold in k-space."""
    vel = field[:, :3].float()
    nx, ny, nz = vel.shape[-3:]
    kx = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=dx, device=vel.device).view(1, nx, 1, 1)
    ky = 2.0 * torch.pi * torch.fft.fftfreq(ny, d=dx, device=vel.device).view(1, 1, ny, 1)
    kz = 2.0 * torch.pi * torch.fft.rfftfreq(nz, d=dx, device=vel.device).view(1, 1, 1, -1)

    u_ft = torch.fft.rfftn(vel[:, 0], dim=(-3, -2, -1))
    v_ft = torch.fft.rfftn(vel[:, 1], dim=(-3, -2, -1))
    w_ft = torch.fft.rfftn(vel[:, 2], dim=(-3, -2, -1))

    k_sq = (kx * kx + ky * ky + kz * kz).clamp(min=1e-12)
    k_dot_u = kx * u_ft + ky * v_ft + kz * w_ft

    u_proj = torch.fft.irfftn(u_ft - kx * k_dot_u / k_sq, s=(nx, ny, nz), dim=(-3, -2, -1))
    v_proj = torch.fft.irfftn(v_ft - ky * k_dot_u / k_sq, s=(nx, ny, nz), dim=(-3, -2, -1))
    w_proj = torch.fft.irfftn(w_ft - kz * k_dot_u / k_sq, s=(nx, ny, nz), dim=(-3, -2, -1))

    out = field.clone()
    out[:, 0] = u_proj.to(field.dtype)
    out[:, 1] = v_proj.to(field.dtype)
    out[:, 2] = w_proj.to(field.dtype)
    return out


class PhysicsInformedSobolevLoss(nn.Module):
    """Combines Relative L2, Spectral Sobolev H1, Incompressibility, and Navier-Stokes Momentum."""

    def __init__(
        self,
        dt: float = 0.05,
        dx: float = 0.0625,
        rel_l2_weight: float = 1.0,
        sobolev_h1_weight: float = 0.35,
        divergence_weight: float = 0.5,
        momentum_pde_weight: float = 0.25,
        rollout_discount: float = 0.85,
    ) -> None:
        super().__init__()
        self.dt = dt
        self.dx = dx
        self.rel_l2_weight = rel_l2_weight
        self.sobolev_h1_weight = sobolev_h1_weight
        self.divergence_weight = divergence_weight
        self.momentum_pde_weight = momentum_pde_weight
        self.rollout_discount = rollout_discount

    def _step_loss(
        self,
        prev_field: torch.Tensor,
        pred_field: torch.Tensor,
        target_field: torch.Tensor,
        reynolds: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = pred_field.size(0)
        diff = (pred_field - target_field).reshape(bsz, -1)
        denom = target_field.reshape(bsz, -1).norm(dim=-1).clamp(min=1e-6)
        rel_l2 = (diff.norm(dim=-1) / denom).mean()

        # Spectral Sobolev H1 semi-norm matching high-frequency vorticity gradients
        px, py, pz = spectral_derivatives_3d(pred_field, self.dx)
        tx, ty, tz = spectral_derivatives_3d(target_field, self.dx)
        h1_num = ((px - tx) ** 2 + (py - ty) ** 2 + (pz - tz) ** 2).mean()
        h1_den = (tx ** 2 + ty ** 2 + tz ** 2).mean().clamp(min=1e-6)
        sobolev_h1 = torch.sqrt(h1_num / h1_den + 1e-8)

        # Incompressibility continuity residual: du/dx + dv/dy + dw/dz == 0
        div_u = px[:, 0] + py[:, 1] + pz[:, 2]
        div_loss = (div_u ** 2).mean()

        # Semi-implicit 3D Navier-Stokes x-momentum residual: du/dt + (u.grad)u + dp/dx - nu * lap(u)
        du_dt = (pred_field[:, 0] - prev_field[:, 0]) / self.dt
        adv_x = (
            pred_field[:, 0] * px[:, 0]
            + pred_field[:, 1] * py[:, 0]
            + pred_field[:, 2] * pz[:, 0]
        )
        dp_dx = px[:, 3]
        uxx, _, _ = spectral_derivatives_3d(px[:, 0:1], self.dx)
        _, uyy, _ = spectral_derivatives_3d(py[:, 0:1], self.dx)
        _, _, uzz = spectral_derivatives_3d(pz[:, 0:1], self.dx)
        nu = (1.0 / reynolds.clamp(min=10.0)).view(bsz, 1, 1, 1)
        lap_u = (uxx + uyy + uzz).squeeze(1)
        mom_res = du_dt + adv_x + dp_dx - nu * lap_u
        momentum_loss = (mom_res ** 2).mean()

        total = (
            self.rel_l2_weight * rel_l2
            + self.sobolev_h1_weight * sobolev_h1
            + self.divergence_weight * div_loss
            + self.momentum_pde_weight * momentum_loss
        )
        return {
            "total": total,
            "rel_l2": rel_l2.detach(),
            "sobolev_h1": sobolev_h1.detach(),
            "div_loss": div_loss.detach(),
            "momentum": momentum_loss.detach(),
        }

    def forward(
        self,
        init_field: torch.Tensor,
        pred_rollout: torch.Tensor,
        target_rollout: torch.Tensor,
        reynolds: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # pred_rollout, target_rollout: [B, K, 5, Nx, Ny, Nz]
        steps = pred_rollout.size(1)
        total_acc = torch.zeros((), device=pred_rollout.device)
        rel_acc = torch.zeros((), device=pred_rollout.device)
        div_acc = torch.zeros((), device=pred_rollout.device)
        mom_acc = torch.zeros((), device=pred_rollout.device)

        weight_sum = 0.0
        prev = init_field
        for k in range(steps):
            w = self.rollout_discount ** k
            step_m = self._step_loss(prev, pred_rollout[:, k], target_rollout[:, k], reynolds)
            total_acc = total_acc + w * step_m["total"]
            rel_acc = rel_acc + w * step_m["rel_l2"]
            div_acc = div_acc + w * step_m["div_loss"]
            mom_acc = mom_acc + w * step_m["momentum"]
            weight_sum += w
            prev = pred_rollout[:, k].detach()

        return {
            "loss": total_acc / weight_sum,
            "rel_l2": rel_acc / weight_sum,
            "div_loss": div_acc / weight_sum,
            "momentum": mom_acc / weight_sum,
        }
