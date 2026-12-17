from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class AlmgrenChrissRoughSDELoss(nn.Module):
    """
    Quantitative execution & microstructure stochastic control loss:
      1. Nonlinear Almgren-Chriss Implementation Shortfall (permanent + temporary impact)
      2. Rockafellar-Uryasev differentiable Conditional Value-at-Risk (CVaR_alpha) tail risk
      3. Asymmetric Pinball quantile loss on volatility forecasting
      4. Pathwise Neural SDE score calibration + HJB value critic TD-consistency
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.w_is = lcfg["shortfall_weight"]
        self.alpha = lcfg["cvar_alpha"]
        self.w_cvar = lcfg["cvar_weight"]
        self.w_pinball = lcfg["pinball_weight"]
        self.w_sde = lcfg["sde_score_weight"]
        self.eta = lcfg["perm_impact_eta"]
        self.gamma = lcfg["temp_impact_gamma"]
        self.var_threshold = nn.Parameter(torch.tensor(0.01))

    def forward(self, out: Dict[str, torch.Tensor], batch) -> Dict[str, torch.Tensor]:
        slices = out["slice_schedule"]        # [B, H]
        mkt_mix = out["market_mix"]           # [B, H]

        # Permanent price impact accumulates linearly; temporary impact scales as power-law v^{1.5}
        cum_traded = torch.cumsum(slices, dim=1)
        perm_impact = self.eta * cum_traded
        temp_impact = self.gamma * (slices.clamp(min=1e-6).pow(1.5)) * (0.5 + mkt_mix)

        # Realized execution cost relative to arrival mid-price
        adverse_move = batch.future_mid_ret + perm_impact + temp_impact
        shortfall_per_traj = (slices * adverse_move).sum(dim=1)  # [B]

        # Differentiable CVaR_alpha surrogate: VaR + (1 / (1 - alpha)) * E[max(Cost - VaR, 0)]
        cvar_loss = self.var_threshold + F.relu(shortfall_per_traj - self.var_threshold).mean() / (1.0 - self.alpha)

        # Pinball loss (q=0.90) on rough volatility prediction
        vol_err = batch.future_vol - out["pred_vol"]
        pinball = torch.maximum(0.9 * vol_err, -0.1 * vol_err).mean()

        sde_mse = F.mse_loss(out["pred_ret"], batch.future_mid_ret)
        critic_loss = F.smooth_l1_loss(out["value_est"], shortfall_per_traj.detach())

        total = (
            self.w_is * shortfall_per_traj.mean()
            + self.w_cvar * cvar_loss
            + self.w_pinball * pinball
            + self.w_sde * (sde_mse + 0.25 * critic_loss)
        )
        return {
            "total": total,
            "shortfall_bps": (shortfall_per_traj.mean() * 1e4).detach(),
            "cvar": cvar_loss.detach(),
            "sde_mse": sde_mse.detach(),
        }
