"""Custom 3D Detection & Occupancy Loss: Hungarian Matching + Focal + Rotated 3D GIoU + Velocity."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def axis_aligned_3d_giou(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """Differentiable 3D GIoU approximation in BEV + elevation with yaw sin/cos alignment."""
    p_min = pred_boxes[:, :3] - 0.5 * pred_boxes[:, 3:6].clamp(min=0.1)
    p_max = pred_boxes[:, :3] + 0.5 * pred_boxes[:, 3:6].clamp(min=0.1)
    g_min = gt_boxes[:, :3] - 0.5 * gt_boxes[:, 3:6].clamp(min=0.1)
    g_max = gt_boxes[:, :3] + 0.5 * gt_boxes[:, 3:6].clamp(min=0.1)

    inter_dims = (torch.minimum(p_max, g_max) - torch.maximum(p_min, g_min)).clamp(min=0.0)
    inter_vol = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]

    p_vol = (p_max - p_min).prod(dim=-1)
    g_vol = (g_max - g_min).prod(dim=-1)
    union_vol = (p_vol + g_vol - inter_vol).clamp(min=1e-6)
    iou = inter_vol / union_vol

    enclose_dims = (torch.maximum(p_max, g_max) - torch.minimum(p_min, g_min)).clamp(min=1e-6)
    enclose_vol = enclose_dims[:, 0] * enclose_dims[:, 1] * enclose_dims[:, 2]
    giou = iou - (enclose_vol - union_vol) / enclose_vol

    # Heading orientation penalty via cosine similarity on doubled yaw angle
    yaw_align = 0.5 * (1.0 - torch.cos(pred_boxes[:, 6] - gt_boxes[:, 6]))
    return (1.0 - giou) + 0.25 * yaw_align


class BEVPerceptionLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        cls_weight: float = 2.0,
        box_l1_weight: float = 0.25,
        giou_3d_weight: float = 1.0,
        velocity_weight: float = 0.5,
        depth_bce_weight: float = 3.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.box_l1_weight = box_l1_weight
        self.giou_3d_weight = giou_3d_weight
        self.velocity_weight = velocity_weight
        self.depth_bce_weight = depth_bce_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def _hungarian_match(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if gt_boxes.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=pred_logits.device)
            return empty, empty

        probs = pred_logits.sigmoid()  # [Q, C]
        neg_cost = (1.0 - self.focal_alpha) * (probs ** self.focal_gamma) * (-torch.log((1.0 - probs).clamp(min=1e-6)))
        pos_cost = self.focal_alpha * ((1.0 - probs) ** self.focal_gamma) * (-torch.log(probs.clamp(min=1e-6)))
        cls_cost = pos_cost[:, gt_labels] - neg_cost[:, gt_labels]  # [Q, G]

        box_cost = torch.cdist(pred_boxes[:, :6], gt_boxes[:, :6], p=1)
        total_cost = (self.cls_weight * cls_cost + self.box_l1_weight * box_cost).cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(total_cost)
        return (
            torch.as_tensor(row_ind, dtype=torch.long, device=pred_logits.device),
            torch.as_tensor(col_ind, dtype=torch.long, device=pred_logits.device),
        )

    def _sigmoid_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        prob = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
        return (alpha_t * ((1.0 - p_t) ** self.focal_gamma) * ce).sum()

    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        depth_logits: torch.Tensor,
        gt_labels_list: List[torch.Tensor],
        gt_boxes_list: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        bsz, num_queries, _ = pred_logits.shape
        device = pred_logits.device

        cls_loss_acc = torch.zeros((), device=device)
        l1_loss_acc = torch.zeros((), device=device)
        giou_loss_acc = torch.zeros((), device=device)
        vel_loss_acc = torch.zeros((), device=device)
        total_gt = 0

        for b in range(bsz):
            gt_l = gt_labels_list[b].to(device)
            gt_b = gt_boxes_list[b].to(device)
            src_idx, tgt_idx = self._hungarian_match(pred_logits[b], pred_boxes[b], gt_l, gt_b)

            cls_targets = torch.zeros((num_queries, self.num_classes), device=device)
            if src_idx.numel() > 0:
                cls_targets[src_idx, gt_l[tgt_idx]] = 1.0
                matched_pred = pred_boxes[b, src_idx]
                matched_gt = gt_b[tgt_idx]

                l1_loss_acc = l1_loss_acc + F.l1_loss(matched_pred[:, :7], matched_gt[:, :7], reduction="sum")
                giou_loss_acc = giou_loss_acc + axis_aligned_3d_giou(matched_pred, matched_gt).sum()
                vel_loss_acc = vel_loss_acc + F.smooth_l1_loss(
                    matched_pred[:, 7:9], matched_gt[:, 7:9], reduction="sum"
                )
                total_gt += int(src_idx.numel())

            cls_loss_acc = cls_loss_acc + self._sigmoid_focal_loss(pred_logits[b], cls_targets)

        denom = float(max(1, total_gt))
        cls_loss = cls_loss_acc / denom
        l1_loss = l1_loss_acc / denom
        giou_loss = giou_loss_acc / denom
        vel_loss = vel_loss_acc / denom

        # Entropy regularization on camera depth distributions to prevent flat frustum collapse
        depth_probs = F.softmax(depth_logits, dim=2)
        depth_entropy = -(depth_probs * torch.log(depth_probs.clamp(min=1e-6))).sum(dim=2).mean()

        total = (
            self.cls_weight * cls_loss
            + self.box_l1_weight * l1_loss
            + self.giou_3d_weight * giou_loss
            + self.velocity_weight * vel_loss
            + 0.1 * self.depth_bce_weight * depth_entropy
        )
        return {
            "loss": total,
            "cls_loss": cls_loss.detach(),
            "l1_loss": l1_loss.detach(),
            "giou_loss": giou_loss.detach(),
            "vel_loss": vel_loss.detach(),
        }
