from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.spectral_sam_triton import complex_deformable_attention


class WavelengthConditionedHSIEncoder(nn.Module):
    """
    Continuous physical-wavelength conditioned hyperspectral encoder.
    Generates dynamic 1x1 spectral projection weights from physical wavelengths lambda (nm)
    so the same backbone handles heterogeneous satellite sensors.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.wave_mlp = nn.Sequential(
            nn.Linear(16, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )
        self.spatial_blocks = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.GELU(),
        )

    def _fourier_wavelength_encoding(self, wavelengths_nm: torch.Tensor) -> torch.Tensor:
        # wavelengths_nm: [B, C_lambda] -> [B, C_lambda, 16]
        norm_lam = (wavelengths_nm - 400.0) / 2100.0
        freqs = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=wavelengths_nm.device, dtype=wavelengths_nm.dtype)
        angles = norm_lam.unsqueeze(-1) * freqs * math.pi
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, hsi: torch.Tensor, wavelengths_nm: torch.Tensor) -> torch.Tensor:
        # Dynamic spectral aggregation: sum_c hsi[b, c, h, w] * W(lambda_c)
        w_feat = self.wave_mlp(self._fourier_wavelength_encoding(wavelengths_nm))  # [B, C_lam, D]
        proj = torch.einsum("bchw,bcd->bdhw", hsi, w_feat) / math.sqrt(hsi.shape[1])
        return self.spatial_blocks(proj)


class ComplexPolarimetricSARBranch(nn.Module):
    """Complex-valued ConvNeXt + Custom CUDA Wirtinger Complex Deformable Attention for dual-pol SAR."""

    def __init__(self, in_pol: int, embed_dim: int, deform_points: int = 4) -> None:
        super().__init__()
        self.deform_points = deform_points
        self.conv_re = nn.Conv2d(in_pol, embed_dim, kernel_size=3, padding=1)
        self.conv_im = nn.Conv2d(in_pol, embed_dim, kernel_size=3, padding=1)
        self.offset_head = nn.Conv2d(embed_dim * 2, deform_points * 2, kernel_size=3, padding=1)
        self.attn_head = nn.Conv2d(embed_dim * 2, deform_points * 2, kernel_size=3, padding=1)
        self.fuse_mag_phase = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1)

    def forward(self, sar_complex: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xr, xi = sar_complex.real, sar_complex.imag
        # Complex convolution: (W_r + i W_i) * (x_r + i x_i)
        yr = F.gelu(self.conv_re(xr) - self.conv_im(xi))
        yi = F.gelu(self.conv_re(xi) + self.conv_im(xr))

        cat = torch.cat([yr, yi], dim=1)
        b, _, h, w = cat.shape
        offsets = 3.0 * torch.tanh(self.offset_head(cat)).view(b, self.deform_points, 2, h, w)
        raw_attn = self.attn_head(cat).view(b, self.deform_points, 2, h, w)
        a_re = F.softmax(raw_attn[:, :, 0], dim=1)
        a_im = 0.25 * torch.tanh(raw_attn[:, :, 1])

        # Custom CUDA Wirtinger complex deformable attention
        dr, di = complex_deformable_attention(yr, yi, offsets, a_re, a_im)
        sar_complex_feat = torch.complex(dr, di)
        real_feat = self.fuse_mag_phase(torch.cat([dr, di], dim=1))
        return real_feat, sar_complex_feat


class CrossSensorEarthFoundationModel(nn.Module):
    """
    All-weather Earth Observation Foundation Model:
      - Branch A: Continuous-Wavelength Hyperspectral Spectral-Spatial Encoder
      - Branch B: Complex-Valued Polarimetric SAR Encoder (CUDA Deformable Complex Attention)
      - Branch C: DEM Topography + Spherical Geo-Coord Prior
      - Fusion: Cloud-Aware Sensor-Availability Gating + Mask2Former-style Dense Segmentation + HSI Reconstruction
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        dcfg, mcfg = cfg["data"], cfg["model"]
        dim = mcfg["embed_dim"]

        self.hsi_encoder = WavelengthConditionedHSIEncoder(dim)
        self.sar_encoder = ComplexPolarimetricSARBranch(dcfg["sar_pol_channels"], dim, mcfg["deform_points"])
        self.dem_encoder = nn.Sequential(nn.Conv2d(4, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU())

        self.sensor_gate = nn.Sequential(nn.Conv2d(dim * 3, dim, 1), nn.GroupNorm(8, dim), nn.GELU())
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.seg_head = nn.Conv2d(dim, dcfg["num_classes"], kernel_size=1)
        self.hsi_recon_head = nn.Conv2d(dim, dcfg["num_hsi_bands"], kernel_size=1)

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        hsi_feat = self.hsi_encoder(batch.hsi, batch.wavelengths_nm)
        sar_feat, sar_complex_feat = self.sar_encoder(batch.sar_complex)
        dem_feat = self.dem_encoder(batch.dem_geo)

        # Mask optical branch for cloudy scenes so SAR + DEM seamlessly carry the prediction
        opt_mask = batch.optical_valid.float().view(-1, 1, 1, 1)
        gated_hsi = hsi_feat * opt_mask

        fused = self.sensor_gate(torch.cat([gated_hsi, sar_feat, dem_feat], dim=1))
        decoded = self.decoder(fused)

        seg_logits = self.seg_head(decoded)
        # Reconstruct hyperspectral reflectance from SAR+DEM (self-supervised cross-sensor bridge)
        recon_hsi = torch.sigmoid(self.hsi_recon_head(self.decoder(sar_feat + dem_feat)))

        return {
            "seg_logits": seg_logits,
            "recon_hsi": recon_hsi,
            "hsi_emb": F.normalize(hsi_feat.mean(dim=(-1, -2)), dim=-1),
            "sar_emb": F.normalize(sar_feat.mean(dim=(-1, -2)), dim=-1),
            "sar_complex_feat": sar_complex_feat,
        }
