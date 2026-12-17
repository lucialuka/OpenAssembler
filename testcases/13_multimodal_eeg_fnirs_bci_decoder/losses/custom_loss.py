from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class RiemannianCORALContrastiveLoss(nn.Module):
    """
    Multi-objective cross-subject BCI training loss:
      1. Label-smoothed Focal classification loss
      2. Cross-modal EEG <-> fNIRS symmetric InfoNCE contrastive loss
      3. Log-Euclidean Riemannian domain alignment across subjects (disperses subject shifts)
      4. Domain-adversarial subject confusion cross-entropy
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.w_airm = lcfg["airm_align_weight"]
        self.w_cl = lcfg["contrastive_weight"]
        self.w_adv = lcfg["adversarial_weight"]
        self.gamma = lcfg["focal_gamma"]
        self.smoothing = lcfg["label_smoothing"]
        self.temp = lcfg["temperature"]

    def forward(self, out: Dict[str, torch.Tensor], batch) -> Dict[str, torch.Tensor]:
        ce = F.cross_entropy(out["logits"], batch.label, label_smoothing=self.smoothing, reduction="none")
        pt = torch.exp(-ce)
        focal = (((1.0 - pt) ** self.gamma) * ce).mean()

        # Symmetric EEG-fNIRS InfoNCE alignment
        sim = (out["eeg_emb"] @ out["fnirs_emb"].T) / self.temp
        targets = torch.arange(sim.shape[0], device=sim.device)
        contrastive = 0.5 * (F.cross_entropy(sim, targets) + F.cross_entropy(sim.T, targets))

        # Log-Euclidean Riemannian alignment toward batch Fréchet mean across subjects
        spd_log = out["spd_log"]  # [B, S, S]
        global_mean = spd_log.mean(dim=0, keepdim=True)
        unique_subjs = torch.unique(batch.subject_id)
        align_terms = []
        for s in unique_subjs:
            mask = batch.subject_id == s
            if mask.sum() >= 2:
                subj_mean = spd_log[mask].mean(dim=0, keepdim=True)
                align_terms.append((subj_mean - global_mean).pow(2).mean())
        airm_align = torch.stack(align_terms).mean() if align_terms else spd_log.new_tensor(0.0)

        adv_loss = F.cross_entropy(out["subj_logits"], batch.subject_id)
        total = focal + self.w_cl * contrastive + self.w_airm * airm_align + self.w_adv * adv_loss
        return {
            "total": total,
            "focal": focal.detach(),
            "contrastive": contrastive.detach(),
            "airm_align": airm_align.detach(),
        }
