from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.spectral_sam_triton import spectral_angle_mapper


class SpectralAngleComplexCoherenceLoss(nn.Module):
    """
    Multi-modal geospatial remote sensing loss:
      1. Boundary-weighted Focal land-cover segmentation loss
      2. Triton Spectral Angle Mapper (SAM) cross-sensor hyperspectral reflectance reconstruction loss
      3. Complex-valued SAR interferometric phase spatial coherence regularizer
      4. Cross-sensor InfoNCE contrastive alignment between Hyperspectral & SAR embeddings
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.w_sam = lcfg["sam_weight"]
        self.w_coh = lcfg["phase_coherence_weight"]
        self.w_seg = lcfg["boundary_focal_weight"]
        self.w_nce = lcfg["cross_sensor_nce_weight"]
        self.temp = lcfg["nce_temperature"]

    def forward(self, out: Dict[str, torch.Tensor], batch) -> Dict[str, torch.Tensor]:
        ce = F.cross_entropy(out["seg_logits"], batch.seg_mask, reduction="none")
        pt = torch.exp(-ce)
        seg_focal = (((1.0 - pt) ** 2.0) * ce).mean()

        # Spectral Angle Mapper reconstruction loss (radians) + L1 reflectance fidelity
        sam_rad = spectral_angle_mapper(out["recon_hsi"], batch.hsi).mean()
        sam_loss = sam_rad + F.l1_loss(out["recon_hsi"], batch.hsi)

        # Complex interferometric phase coherence: penalize noisy unit-phasor jumps across adjacent pixels
        z = out["sar_complex_feat"]
        unit_phasor = z / (z.abs() + 1e-5)
        dx_coh = (unit_phasor[:, :, :, 1:] * unit_phasor[:, :, :, :-1].conj()).real
        dy_coh = (unit_phasor[:, :, 1:, :] * unit_phasor[:, :, :-1, :].conj()).real
        phase_loss = 0.5 * ((1.0 - dx_coh).mean() + (1.0 - dy_coh).mean())

        # Cross-sensor HSI <-> SAR InfoNCE alignment
        sim = (out["hsi_emb"] @ out["sar_emb"].T) / self.temp
        labels = torch.arange(sim.shape[0], device=sim.device)
        nce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

        total = self.w_seg * seg_focal + self.w_sam * sam_loss + self.w_coh * phase_loss + self.w_nce * nce
        return {
            "total": total,
            "seg_focal": seg_focal.detach(),
            "sam_rad": sam_rad.detach(),
            "phase_loss": phase_loss.detach(),
            "nce": nce.detach(),
        }
