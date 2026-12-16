"""Custom Structural Biology Losses: Clamped FAPE + SO(3) Geodesic Score + Clash Penalty."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_clamped_fape(
    pred_rots: torch.Tensor,
    pred_trans: torch.Tensor,
    gt_rots: torch.Tensor,
    gt_trans: torch.Tensor,
    mask: torch.Tensor,
    clamp_distance: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """AlphaFold2-style Frame-Aligned Point Error measuring SE(3)-invariant backbone accuracy."""
    # Express every atom j in every residue frame i: R_i^T (t_j - t_i)
    pred_diff = pred_trans.unsqueeze(1) - pred_trans.unsqueeze(2)  # [B, N, N, 3]
    gt_diff = gt_trans.unsqueeze(1) - gt_trans.unsqueeze(2)

    pred_local = torch.einsum("bijk,bijk->bij", pred_rots.unsqueeze(2).transpose(-1, -2)[..., 0], pred_diff)
    # Full 3D rotation projection
    pred_local_3d = torch.einsum("bikl,bijk->bijl", pred_rots, pred_diff)
    gt_local_3d = torch.einsum("bikl,bijk->bijl", gt_rots, gt_diff)
    _ = pred_local  # silence unused helper symbol

    err = torch.sqrt(((pred_local_3d - gt_local_3d) ** 2).sum(dim=-1) + eps)
    err = err.clamp(max=clamp_distance) / clamp_distance
    pair_mask = mask.unsqueeze(1) * mask.unsqueeze(2)
    return (err * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)


def so3_geodesic_loss(pred_rots: torch.Tensor, gt_rots: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Smooth geodesic rotation loss on SO(3): 1 - (tr(R_pred^T R_gt) - 1) / 2."""
    rel = torch.einsum("bnji,bnjk->bnik", pred_rots, gt_rots)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(min=-1.0 + 1e-5, max=1.0 - 1e-5)
    loss = 1.0 - cos_theta
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def steric_clash_penalty(
    pred_trans: torch.Tensor,
    mask: torch.Tensor,
    min_dist: float = 3.6,
) -> torch.Tensor:
    """Penalizes non-adjacent Ca atoms violating van der Waals minimum separation."""
    bsz, n, _ = pred_trans.shape
    dists = torch.cdist(pred_trans, pred_trans)  # [B, N, N]
    idx = torch.arange(n, device=pred_trans.device)
    non_adj = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > 1
    pair_mask = (mask.unsqueeze(1) * mask.unsqueeze(2)) * non_adj.float().unsqueeze(0)
    violation = F.relu(min_dist - dists) * pair_mask
    return (violation ** 2).sum() / pair_mask.sum().clamp(min=1.0)


class SE3StructureLoss(nn.Module):
    def __init__(
        self,
        fape_weight: float = 1.0,
        fape_clamp_distance: float = 10.0,
        rot_score_weight: float = 0.5,
        trans_score_weight: float = 1.0,
        distogram_weight: float = 0.3,
        clash_weight: float = 0.25,
        clash_min_dist: float = 3.6,
    ) -> None:
        super().__init__()
        self.fape_weight = fape_weight
        self.fape_clamp_distance = fape_clamp_distance
        self.rot_score_weight = rot_score_weight
        self.trans_score_weight = trans_score_weight
        self.distogram_weight = distogram_weight
        self.clash_weight = clash_weight
        self.clash_min_dist = clash_min_dist

    def forward(
        self,
        pred_rots: torch.Tensor,
        pred_trans: torch.Tensor,
        distogram_logits: torch.Tensor,
        gt_rots: torch.Tensor,
        gt_trans: torch.Tensor,
        mask: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        fape = compute_clamped_fape(
            pred_rots, pred_trans, gt_rots, gt_trans, mask, clamp_distance=self.fape_clamp_distance
        )
        rot_loss = so3_geodesic_loss(pred_rots, gt_rots, mask)
        trans_mse = (((pred_trans - gt_trans) ** 2).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)

        # Pairwise Ca-Ca binned distogram supervision (32 bins across 2A..22A)
        gt_dists = torch.cdist(gt_trans, gt_trans)
        bins = torch.linspace(2.0, 22.0, distogram_logits.size(-1) - 1, device=gt_trans.device)
        gt_bins = torch.bucketize(gt_dists, bins)
        pair_mask = mask.unsqueeze(1) * mask.unsqueeze(2)
        dist_ce = F.cross_entropy(
            distogram_logits.permute(0, 3, 1, 2),
            gt_bins,
            reduction="none",
        )
        distogram_loss = (dist_ce * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)

        # Weight clash penalty more heavily at low-noise diffusion timesteps (t < 0.25)
        low_t_weight = (timesteps < 0.25).float().mean()
        clash = steric_clash_penalty(pred_trans, mask, min_dist=self.clash_min_dist)

        total = (
            self.fape_weight * fape
            + self.rot_score_weight * rot_loss
            + self.trans_score_weight * (trans_mse / 100.0)
            + self.distogram_weight * distogram_loss
            + self.clash_weight * (0.2 + 0.8 * low_t_weight) * clash
        )
        return {
            "loss": total,
            "fape": fape.detach(),
            "rot_loss": rot_loss.detach(),
            "distogram": distogram_loss.detach(),
            "clash": clash.detach(),
        }
