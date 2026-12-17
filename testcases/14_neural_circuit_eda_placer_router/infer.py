from __future__ import annotations

import argparse
import json

import torch

from data.distributed_loader import PartitionedNetlistDataset, collate_csr_netlists
from kernels.eda_ops import compute_wa_hpwl
from models.architecture import HypergraphDiffusionCircuitPlacer


class LegalizedCircuitPlacer:
    """Conditional reverse-diffusion placer with deterministic Abacus row legalization."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = HypergraphDiffusionCircuitPlacer(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @staticmethod
    def abacus_row_legalize(xy: torch.Tensor, sizes: torch.Tensor, row_height: float = 0.03125) -> torch.Tensor:
        """Snaps cells to standard rows and removes horizontal overlap via greedy left-to-right sweep."""
        legal = xy.clone().cpu()
        sizes_cpu = sizes.cpu()
        num_rows = max(1, int(1.0 / row_height))
        row_ids = (legal[:, 1] * num_rows).long().clamp(0, num_rows - 1)
        legal[:, 1] = (row_ids.float() + 0.5) * row_height

        for r in range(num_rows):
            idx = torch.nonzero(row_ids == r, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            order = idx[torch.argsort(legal[idx, 0])]
            cursor = 0.02
            for cell in order:
                w = float(sizes_cpu[cell, 0])
                x_pos = max(float(legal[cell, 0]), cursor)
                legal[cell, 0] = min(x_pos, 0.98 - w * 0.5)
                cursor = float(legal[cell, 0]) + w * 0.52
        return legal

    @torch.inference_mode()
    def place_netlist(self, batch) -> tuple[torch.Tensor, float]:
        for field in batch.__dataclass_fields__:
            v = getattr(batch, field)
            if isinstance(v, torch.Tensor):
                setattr(batch, field, v.to(self.device))

        steps = self.cfg["infer"]["langevin_steps"]
        xy = torch.rand_like(batch.target_xy) * 0.6 + 0.2
        for s in range(steps, 0, -1):
            t_val = torch.full((batch.num_graphs,), s / steps, device=self.device)
            out = self.model(batch, xy, t_val)
            xy = 0.7 * xy + 0.3 * out["pred_xy"]

        legal_xy = self.abacus_row_legalize(xy, batch.cell_sizes, self.cfg["infer"]["row_height"]).to(self.device)
        hpwl = float(compute_wa_hpwl(legal_xy, batch.net_ptr, batch.net_pins, batch.net_weights).item())
        return legal_xy.cpu(), hpwl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default="def_placement.json")
    args = parser.parse_args()

    placer = LegalizedCircuitPlacer(args.checkpoint)
    ds = PartitionedNetlistDataset(placer.cfg, split="val")
    batch = collate_csr_netlists([ds[0]])
    coords, hpwl = placer.place_netlist(batch)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"hpwl": hpwl, "num_cells": coords.shape[0], "coords": coords[:20].tolist()}, f, indent=2)
    print(f"Legalized {coords.shape[0]} cells | Final WA-HPWL={hpwl:.4f}")


if __name__ == "__main__":
    main()
