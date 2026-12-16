"""Custom composite loss for Hybrid Mamba-MoE: CE + Router Load Balance + Z-Loss + MTP KL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouterStats:
    router_logits: torch.Tensor  # [B*L, E]
    expert_indices: torch.Tensor  # [B*L, K]
    router_probs: torch.Tensor  # [B*L, E]


class HybridMoELoss(nn.Module):
    """Combines next-token cross-entropy, Switch/Sinkhorn balance, router z-loss, and MTP KL."""

    def __init__(
        self,
        num_experts: int,
        aux_balance_weight: float = 0.02,
        router_z_loss_weight: float = 0.001,
        mtp_weight: float = 0.25,
        mtp_temperature: float = 1.5,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.aux_balance_weight = aux_balance_weight
        self.router_z_loss_weight = router_z_loss_weight
        self.mtp_weight = mtp_weight
        self.mtp_temperature = mtp_temperature
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index

    def _compute_router_aux(self, stats_list: List[RouterStats]) -> Dict[str, torch.Tensor]:
        if not stats_list:
            zero = torch.tensor(0.0)
            return {"balance_loss": zero, "z_loss": zero}

        device = stats_list[0].router_logits.device
        balance_acc = torch.zeros((), device=device, dtype=torch.float32)
        z_acc = torch.zeros((), device=device, dtype=torch.float32)

        for stats in stats_list:
            probs = stats.router_probs.float()  # [T, E]
            logits = stats.router_logits.float()  # [T, E]
            indices = stats.expert_indices  # [T, K]

            # Fraction of tokens dispatched to each expert across Top-K assignments
            one_hot = F.one_hot(indices, num_classes=self.num_experts).float()  # [T, K, E]
            tokens_per_expert = one_hot.sum(dim=1).mean(dim=0)  # [E]
            mean_prob_per_expert = probs.mean(dim=0)  # [E]

            # Switch-style load balancing objective scaled by number of experts
            balance_acc = balance_acc + self.num_experts * torch.sum(
                tokens_per_expert * mean_prob_per_expert
            )

            # Router Z-loss: penalizes squared logsumexp to curb BF16 router overflow
            log_z = torch.logsumexp(logits, dim=-1)
            z_acc = z_acc + torch.mean(log_z * log_z)

        n_layers = float(len(stats_list))
        return {
            "balance_loss": balance_acc / n_layers,
            "z_loss": z_acc / n_layers,
        }

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        router_stats: List[RouterStats],
        mtp_logits: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        # Primary autoregressive next-token cross-entropy
        vocab = logits.size(-1)
        ce_loss = F.cross_entropy(
            logits.reshape(-1, vocab),
            labels.reshape(-1),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )

        aux = self._compute_router_aux(router_stats)
        balance_loss = aux["balance_loss"].to(logits.device)
        z_loss = aux["z_loss"].to(logits.device)

        # Multi-Token Prediction (MTP) future horizon supervision + soft teacher KL
        mtp_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        if mtp_logits:
            t_temp = self.mtp_temperature
            valid_horizons = 0
            for k, future_logits in enumerate(mtp_logits, start=1):
                if labels.size(1) <= k:
                    continue
                target_k = labels[:, k:]
                pred_k = future_logits[:, :-k, :]
                ce_k = F.cross_entropy(
                    pred_k.reshape(-1, vocab),
                    target_k.reshape(-1),
                    ignore_index=self.ignore_index,
                )
                # Self-distillation alignment against detached primary distribution shifted by k
                teacher = F.softmax(logits[:, k:, :].detach() / t_temp, dim=-1)
                student_log = F.log_softmax(pred_k / t_temp, dim=-1)
                kl_k = F.kl_div(student_log, teacher, reduction="batchmean") * (t_temp * t_temp)
                mtp_loss = mtp_loss + 0.7 * ce_k + 0.3 * kl_k
                valid_horizons += 1
            if valid_horizons > 0:
                mtp_loss = mtp_loss / float(valid_horizons)

        total_loss = (
            ce_loss
            + self.aux_balance_weight * balance_loss
            + self.router_z_loss_weight * z_loss
            + self.mtp_weight * mtp_loss
        )

        return {
            "loss": total_loss,
            "ce_loss": ce_loss.detach(),
            "balance_loss": balance_loss.detach(),
            "z_loss": z_loss.detach(),
            "mtp_loss": mtp_loss.detach(),
        }
