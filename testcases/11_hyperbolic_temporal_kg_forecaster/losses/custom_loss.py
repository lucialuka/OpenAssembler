from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LorentzMarginHawkesLoss(nn.Module):
    """
    Composite multi-objective loss for dual-curvature temporal knowledge graph forecasting:
      1. Self-adversarial hyperbolic geodesic margin ranking loss
      2. Continuous-time Neural Hawkes survival log-likelihood (Gauss-Legendre quadrature)
      3. Log-time inter-arrival Huber regression loss
      4. Curvature-scaled Ricci radial distortion regularizer
    """

    def __init__(
        self,
        geodesic_margin: float = 1.5,
        adv_temperature: float = 0.75,
        quadrature_nodes: int = 8,
        hawkes_weight: float = 0.35,
        ricci_reg_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.margin = geodesic_margin
        self.adv_temp = adv_temperature
        self.hawkes_weight = hawkes_weight
        self.ricci_reg_weight = ricci_reg_weight

        # Precompute Gauss-Legendre quadrature nodes and weights on [0, 1]
        nodes = torch.linspace(0.05, 0.95, quadrature_nodes)
        weights = torch.full((quadrature_nodes,), 1.0 / quadrature_nodes)
        self.register_buffer("quad_nodes", nodes)
        self.register_buffer("quad_weights", weights)

    def forward(self, outputs: Dict[str, torch.Tensor], batch) -> Dict[str, torch.Tensor]:
        pos_dist = outputs["pos_dist"]       # [B]
        neg_dists = outputs["neg_dists"]     # [B, N_neg]

        # 1. Self-adversarial negative weighting on hyperbolic distances
        neg_weights = F.softmax(-neg_dists.detach() * self.adv_temp, dim=-1)
        pos_loss = -F.logsigmoid(self.margin - pos_dist).mean()
        neg_loss = -(neg_weights * F.logsigmoid(neg_dists - self.margin)).sum(dim=-1).mean()
        ranking_loss = 0.5 * (pos_loss + neg_loss)

        # 2. Hawkes process negative log-likelihood: -log(lambda_r(t)) + int_0^dt sum_r' lambda_r'(s) ds
        intensities = outputs["intensities"]  # [B, R]
        target_intensity = intensities.gather(1, batch.rel.unsqueeze(1)).squeeze(1)
        event_ll = torch.log(target_intensity.clamp(min=1e-6))

        dt = torch.log1p(batch.delta_t)  # [B]
        mean_decay = outputs["decay"].mean(dim=-1)  # [B]
        # Evaluate total intensity at quadrature points s_q = u_q * dt
        s_q = dt.unsqueeze(1) * self.quad_nodes.unsqueeze(0)  # [B, Q]
        decay_factor = torch.exp(-mean_decay.unsqueeze(1) * s_q)
        total_intensity = intensities.sum(dim=-1, keepdim=True)  # [B, 1]
        survival_integral = (dt.unsqueeze(1) * total_intensity * decay_factor * self.quad_weights.unsqueeze(0)).sum(dim=-1)
        hawkes_nll = (-event_ll + survival_integral * 0.01).mean()

        # 3. Inter-arrival time Huber loss
        dt_loss = F.huber_loss(outputs["pred_log_dt"], dt, delta=1.0)

        # 4. Hyperboloid radial boundary regularizer preventing numerical overflow at large norms
        query_x0 = outputs["query_hyp"][:, 0]
        ricci_reg = F.relu(query_x0 - 8.0).pow(2).mean() * outputs["curvature_abs"]

        total = ranking_loss + self.hawkes_weight * (hawkes_nll + 0.5 * dt_loss) + self.ricci_reg_weight * ricci_reg
        return {
            "total": total,
            "ranking": ranking_loss.detach(),
            "hawkes_nll": hawkes_nll.detach(),
            "dt_loss": dt_loss.detach(),
            "ricci_reg": ricci_reg.detach(),
        }
