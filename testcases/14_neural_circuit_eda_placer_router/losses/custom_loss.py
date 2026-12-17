from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.eda_ops import compute_density_grid, compute_wa_hpwl


class WirelengthElectrostaticTimingLoss(nn.Module):
    """
    Primal-dual VLSI physical design loss:
      1. Custom CUDA Weighted-Average HPWL wirelength objective
      2. Electrostatic bin density overflow penalty (scaled by adaptive Lagrangian multiplier)
      3. RUDY routing congestion KL-alignment loss
      4. Conditional diffusion denoising score matching loss
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.w_hpwl = lcfg["hpwl_weight"]
        self.w_dens = lcfg["density_weight"]
        self.w_rudy = lcfg["rudy_kl_weight"]
        self.w_score = lcfg["score_mse_weight"]
        self.wa_gamma = cfg["model"]["wa_gamma"]
        self.grid_size = cfg["data"]["grid_size"]
        self.target_density = cfg["train"]["target_density"]
        self.register_buffer("dual_lambda", torch.tensor(1.0))

    @torch.no_grad()
    def update_dual_multiplier(self, overflow: torch.Tensor, dual_lr: float = 0.05) -> None:
        self.dual_lambda.add_(dual_lr * overflow).clamp_(0.2, 20.0)

    def forward(self, out: Dict[str, torch.Tensor], batch, eps_target: torch.Tensor) -> Dict[str, torch.Tensor]:
        pred_xy = out["pred_xy"]
        hpwl = compute_wa_hpwl(pred_xy, batch.net_ptr, batch.net_pins, batch.net_weights, gamma=self.wa_gamma)

        pred_density = compute_density_grid(
            pred_xy, batch.cell_sizes, batch.cell_batch_idx, batch.num_graphs, self.grid_size
        )
        overflow = F.relu(pred_density - self.target_density).pow(2).mean()

        # Align predicted RUDY congestion with smooth density excess
        rudy_target = F.avg_pool2d(pred_density.detach().unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
        rudy_loss = F.smooth_l1_loss(out["rudy_map"], rudy_target)

        score_mse = F.mse_loss(out["pred_eps"], eps_target)
        coord_l1 = F.l1_loss(pred_xy, batch.target_xy)

        total = (
            self.w_hpwl * hpwl
            + self.w_dens * self.dual_lambda * overflow
            + self.w_rudy * rudy_loss
            + self.w_score * (score_mse + coord_l1)
        )
        return {
            "total": total,
            "hpwl": hpwl.detach(),
            "overflow": overflow.detach(),
            "score_mse": score_mse.detach(),
        }
