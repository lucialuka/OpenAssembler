from __future__ import annotations

import argparse

import torch

from data.distributed_loader import EarthGeoTileBatch
from models.architecture import CrossSensorEarthFoundationModel


class SlidingWindowGeoInference:
    """
    Large-scene tiled geospatial inference engine with 2D Hann-window cosine blending
    and automatic cloud-cover optical fallback routing.
    """

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = CrossSensorEarthFoundationModel(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.inference_mode()
    def predict_large_scene(
        self,
        hsi: torch.Tensor,
        wavelengths_nm: torch.Tensor,
        sar_complex: torch.Tensor,
        dem_geo: torch.Tensor,
        optical_valid: bool = True,
        window_size: int = 128,
        stride: int = 96,
    ) -> torch.Tensor:
        _, h_full, w_full = hsi.shape
        num_classes = self.cfg["data"]["num_classes"]
        logits_acc = torch.zeros((num_classes, h_full, w_full), device=self.device)
        weight_acc = torch.zeros((1, h_full, w_full), device=self.device)

        hann_1d = torch.hann_window(window_size, device=self.device).clamp(min=0.05)
        hann_2d = (hann_1d.unsqueeze(1) * hann_1d.unsqueeze(0)).unsqueeze(0)  # [1, W, W]

        ys = list(range(0, max(h_full - window_size, 0) + 1, stride))
        xs = list(range(0, max(w_full - window_size, 0) + 1, stride))
        if ys[-1] + window_size < h_full:
            ys.append(h_full - window_size)
        if xs[-1] + window_size < w_full:
            xs.append(w_full - window_size)

        for y0 in ys:
            for x0 in xs:
                y1, x1 = y0 + window_size, x0 + window_size
                tile_batch = EarthGeoTileBatch(
                    hsi=hsi[:, y0:y1, x0:x1].unsqueeze(0).to(self.device),
                    wavelengths_nm=wavelengths_nm.unsqueeze(0).to(self.device),
                    sar_complex=sar_complex[:, y0:y1, x0:x1].unsqueeze(0).to(self.device),
                    dem_geo=dem_geo[:, y0:y1, x0:x1].unsqueeze(0).to(self.device),
                    optical_valid=torch.tensor([optical_valid], dtype=torch.bool, device=self.device),
                    seg_mask=torch.zeros((1, window_size, window_size), dtype=torch.long, device=self.device),
                )
                tile_logits = self.model(tile_batch)["seg_logits"].squeeze(0)
                logits_acc[:, y0:y1, x0:x1] += tile_logits * hann_2d
                weight_acc[:, y0:y1, x0:x1] += hann_2d

        blended = logits_acc / weight_acc.clamp(min=1e-5)
        return blended.argmax(dim=0).cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_mask", type=str, default="flood_map.pt")
    parser.add_argument("--cloudy", action="store_true")
    args = parser.parse_args()

    engine = SlidingWindowGeoInference(args.checkpoint)
    c_hsi = engine.cfg["data"]["num_hsi_bands"]
    scene_h, scene_w = 256, 256
    mask = engine.predict_large_scene(
        hsi=torch.rand(c_hsi, scene_h, scene_w),
        wavelengths_nm=torch.linspace(420.0, 2450.0, c_hsi),
        sar_complex=torch.complex(torch.randn(2, scene_h, scene_w), torch.randn(2, scene_h, scene_w)),
        dem_geo=torch.randn(4, scene_h, scene_w),
        optical_valid=not args.cloudy,
        window_size=engine.cfg["infer"]["window_size"],
        stride=engine.cfg["infer"]["stride"],
    )
    torch.save(mask, args.out_mask)
    print(f"Saved blended geospatial prediction mask {tuple(mask.shape)} to {args.out_mask}")


if __name__ == "__main__":
    main()
