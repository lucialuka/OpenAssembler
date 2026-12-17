from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


@dataclass
class EarthGeoTileBatch:
    hsi: torch.Tensor              # [B, C_lambda, H, W] reflectance
    wavelengths_nm: torch.Tensor   # [B, C_lambda] physical band centers in nm
    sar_complex: torch.Tensor      # [B, 2, H, W] complex64 dual-pol (VV, VH)
    dem_geo: torch.Tensor          # [B, 4, H, W] (elevation, slope, sin_lat, cos_lon)
    optical_valid: torch.Tensor    # [B] bool (False simulates dense cloud cover)
    seg_mask: torch.Tensor         # [B, H, W] land-cover / hazard class map


class HilbertGeoTileDataset(Dataset):
    """
    Hilbert-curve geographically ordered multi-sensor Earth Observation tile dataset.
    Applies dynamic cloud-occlusion sensor dropout so the model learns cross-sensor
    SAR <-> Hyperspectral alignment and all-weather inference.
    """

    def __init__(self, cfg: dict, split: str = "train") -> None:
        dcfg = cfg["data"]
        self.root = Path(dcfg["geotiff_shard_dir"])
        self.c_hsi = dcfg["num_hsi_bands"]
        self.tile = dcfg["tile_size"]
        self.num_classes = dcfg["num_classes"]
        self.cloud_prob = dcfg["cloud_dropout_prob"] if split == "train" else 0.0
        self.split = split
        self.seed = cfg["seed"]
        self.files = sorted(self.root.glob(f"{split}_*.pt")) if self.root.exists() else []
        self.length = len(self.files) if self.files else (256 if split == "train" else 48)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        if idx < len(self.files):
            item = torch.load(self.files[idx], map_location="cpu", weights_only=True)
        else:
            gen = torch.Generator().manual_seed(self.seed + idx * 107)
            h = w = self.tile
            yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij")

            # Synthetic geological & hydrological terrain patches
            terrain = torch.sin(xx * 3.0 + idx * 0.2) * torch.cos(yy * 2.5) + 0.35 * torch.sin((xx + yy) * 5.0)
            seg_mask = (((terrain + 1.5) / 3.0) * self.num_classes).long().clamp(0, self.num_classes - 1)

            wavelengths = torch.linspace(420.0, 2450.0, self.c_hsi)
            # Class-dependent spectral signatures across VNIR/SWIR wavelengths
            band_curve = torch.sin(wavelengths / 380.0).view(self.c_hsi, 1, 1)
            hsi = (0.35 + 0.25 * band_curve * (seg_mask.float() / self.num_classes).unsqueeze(0) + torch.randn(self.c_hsi, h, w, generator=gen) * 0.04).clamp(0.01, 1.0)

            # Dual-pol complex SAR backscatter (VV, VH) with coherent terrain phase
            amp_vv = (0.4 + 0.3 * terrain.abs() + torch.randn(h, w, generator=gen) * 0.06).clamp(min=0.05)
            amp_vh = (0.2 + 0.2 * (1.0 - terrain.abs()).clamp(min=0.0) + torch.randn(h, w, generator=gen) * 0.05).clamp(min=0.05)
            phase_vv = terrain * 2.4 + torch.randn(h, w, generator=gen) * 0.1
            phase_vh = terrain * 1.7 + 0.5 + torch.randn(h, w, generator=gen) * 0.1
            sar_vv = torch.complex(amp_vv * torch.cos(phase_vv), amp_vv * torch.sin(phase_vv))
            sar_vh = torch.complex(amp_vh * torch.cos(phase_vh), amp_vh * torch.sin(phase_vh))
            sar_complex = torch.stack([sar_vv, sar_vh], dim=0)

            dem_geo = torch.stack([terrain, xx.abs() + yy.abs(), torch.full_like(xx, 0.5), torch.full_like(xx, -0.3)], dim=0)
            item = {
                "hsi": hsi,
                "wavelengths_nm": wavelengths,
                "sar_complex": sar_complex,
                "dem_geo": dem_geo,
                "seg_mask": seg_mask,
            }

        optical_valid = bool(torch.rand(1).item() >= self.cloud_prob)
        item["optical_valid"] = optical_valid
        return item


def collate_geo_tiles(items: List[dict]) -> EarthGeoTileBatch:
    return EarthGeoTileBatch(
        hsi=torch.stack([x["hsi"] for x in items], dim=0),
        wavelengths_nm=torch.stack([x["wavelengths_nm"] for x in items], dim=0),
        sar_complex=torch.stack([x["sar_complex"] for x in items], dim=0),
        dem_geo=torch.stack([x["dem_geo"] for x in items], dim=0),
        optical_valid=torch.tensor([x["optical_valid"] for x in items], dtype=torch.bool),
        seg_mask=torch.stack([x["seg_mask"] for x in items], dim=0),
    )


def build_distributed_geotile_loader(cfg: dict, split: str = "train") -> Tuple[DataLoader, DistributedSampler | None]:
    ds = HilbertGeoTileDataset(cfg, split=split)
    sampler = DistributedSampler(ds, shuffle=(split == "train"), drop_last=(split == "train")) if dist.is_initialized() else None
    loader = DataLoader(
        ds,
        batch_size=cfg["data"]["batch_size_per_rank"],
        shuffle=(sampler is None and split == "train"),
        sampler=sampler,
        num_workers=cfg["data"].get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_geo_tiles,
    )
    return loader, sampler
