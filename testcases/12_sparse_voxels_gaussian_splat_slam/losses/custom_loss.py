from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhotometricDepthAnisotropyLoss(nn.Module):
    """
    Composite SLAM & dynamic 3DGS objective:
      1. L1 + Differentiable D-SSIM photometric loss
      2. Scale-invariant Huber inverse-depth consistency
      3. Surfel anisotropy ratio penalty (prevents needle-like floaters)
      4. Binary opacity entropy encouraging crisp surface splats
      5. HexPlane temporal velocity smoothness + IMU twist consistency
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.w_ssim = lcfg["ssim_weight"]
        self.w_depth = lcfg["depth_huber_weight"]
        self.w_aniso = lcfg["anisotropy_weight"]
        self.w_ent = lcfg["opacity_entropy_weight"]
        self.w_vel = lcfg["velocity_smooth_weight"]
        self.w_imu = lcfg["imu_pose_weight"]

    @staticmethod
    def _ssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_x = F.avg_pool2d(x, 3, stride=1, padding=1)
        mu_y = F.avg_pool2d(y, 3, stride=1, padding=1)
        sigma_x = F.avg_pool2d(x * x, 3, stride=1, padding=1) - mu_x * mu_x
        sigma_y = F.avg_pool2d(y * y, 3, stride=1, padding=1) - mu_y * mu_y
        sigma_xy = F.avg_pool2d(x * y, 3, stride=1, padding=1) - mu_x * mu_y
        ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-6
        )
        return (1.0 - ssim).clamp(0.0, 1.0).mean()

    def forward(self, out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        l1_rgb = F.l1_loss(out["pred_rgb"], out["target_rgb"])
        ssim = self._ssim_loss(out["pred_rgb"], out["target_rgb"])
        photo = (1.0 - self.w_ssim) * l1_rgb + self.w_ssim * ssim

        # Inverse depth Huber loss emphasizes near-field geometry
        inv_pred = 1.0 / out["pred_depth"].clamp(min=0.3)
        inv_tgt = 1.0 / out["target_depth"].clamp(min=0.3)
        depth_loss = F.huber_loss(inv_pred, inv_tgt, delta=0.1)

        # Anisotropy penalty on Gaussian principal axes
        scales = out["scales"]
        ratio = scales.max(dim=-1).values / scales.min(dim=-1).values.clamp(min=1e-4)
        aniso = F.relu(ratio - 6.0).mean()

        # Opacity entropy pushes splats toward 0 (prunable) or 1 (opaque surface)
        op = out["opacity"].clamp(1e-4, 1.0 - 1e-4)
        entropy = -(op * torch.log(op) + (1.0 - op) * torch.log(1.0 - op)).mean()

        # Temporal deformation velocity smoothness across keyframes
        d_seq = out["d_xyz_seq"]
        vel_smooth = (d_seq[1:] - d_seq[:-1]).pow(2).mean()

        # SE(3) IMU pre-integration prior consistency
        imu_reg = F.mse_loss(out["delta_twists"], out["imu_twists"] * 0.1)

        total = (
            photo
            + self.w_depth * depth_loss
            + self.w_aniso * aniso
            + self.w_ent * entropy
            + self.w_vel * vel_smooth
            + self.w_imu * imu_reg
        )
        return {
            "total": total,
            "photo": photo.detach(),
            "depth": depth_loss.detach(),
            "aniso": aniso.detach(),
        }
