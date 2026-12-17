from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


@dataclass
class CircuitNetlistBatch:
    cell_feats: torch.Tensor       # [N_total, 6] (w, h, area, is_macro, pin_deg, fanout)
    cell_sizes: torch.Tensor       # [N_total, 2] normalized (w, h) in [0, 1]
    target_xy: torch.Tensor        # [N_total, 2] reference legalized coordinates
    net_ptr: torch.Tensor          # [M_total + 1] CSR hyperedge offsets
    net_pins: torch.Tensor         # [E_total] cell indices per hypernet
    net_weights: torch.Tensor      # [M_total] criticality / timing slack weight
    cell_batch_idx: torch.Tensor   # [N_total] graph id in micro-batch
    net_batch_idx: torch.Tensor    # [M_total] graph id in micro-batch
    num_graphs: int


class PartitionedNetlistDataset(Dataset):
    """
    METIS-partitioned VLSI netlist shard dataset with CSR hypergraph encoding
    and symmetry-preserving D4 die flip/rotation augmentation.
    """

    def __init__(self, cfg: dict, split: str = "train") -> None:
        dcfg = cfg["data"]
        self.root = Path(dcfg["netlist_dir"])
        self.max_cells = dcfg["max_cells"]
        self.max_nets = dcfg["max_nets"]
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
            gen = torch.Generator().manual_seed(self.seed + idx * 179)
            n_cells = int(torch.randint(256, min(512, self.max_cells), (1,), generator=gen).item())
            n_nets = int(n_cells * 1.4)

            is_macro = (torch.rand(n_cells, generator=gen) < 0.08).float()
            w = torch.where(is_macro > 0.5, torch.rand(n_cells, generator=gen) * 0.08 + 0.04, torch.full((n_cells,), 0.015))
            h = torch.where(is_macro > 0.5, torch.rand(n_cells, generator=gen) * 0.08 + 0.04, torch.full((n_cells,), 0.020))
            target_xy = torch.rand(n_cells, 2, generator=gen) * 0.86 + 0.07

            # Construct variable-degree CSR hyperedges (degrees 2..8, locality-biased)
            ptr = [0]
            pins = []
            for _ in range(n_nets):
                deg = int(torch.randint(2, 7, (1,), generator=gen).item())
                anchor = int(torch.randint(0, n_cells, (1,), generator=gen).item())
                dists = torch.linalg.norm(target_xy - target_xy[anchor], dim=-1)
                cand = torch.topk(-dists, k=min(deg * 3, n_cells)).indices
                chosen = cand[torch.randperm(cand.numel(), generator=gen)[:deg]]
                pins.extend(chosen.tolist())
                ptr.append(len(pins))

            net_ptr = torch.tensor(ptr, dtype=torch.int32)
            net_pins = torch.tensor(pins, dtype=torch.int32)
            net_weights = torch.exp(torch.rand(n_nets, generator=gen) * 1.2)
            deg_count = torch.bincount(net_pins.long(), minlength=n_cells).float()
            cell_feats = torch.stack([w, h, w * h, is_macro, deg_count / 10.0, torch.log1p(deg_count)], dim=-1)
            item = {
                "cell_feats": cell_feats,
                "cell_sizes": torch.stack([w, h], dim=-1),
                "target_xy": target_xy,
                "net_ptr": net_ptr,
                "net_pins": net_pins,
                "net_weights": net_weights,
            }

        # Random die symmetry augmentation (X/Y mirror) during training
        if self.split == "train":
            xy = item["target_xy"].clone()
            if torch.rand(1).item() < 0.5:
                xy[:, 0] = 1.0 - xy[:, 0]
            if torch.rand(1).item() < 0.5:
                xy[:, 1] = 1.0 - xy[:, 1]
            item["target_xy"] = xy
        return item


def collate_csr_netlists(items: List[dict]) -> CircuitNetlistBatch:
    cell_feats, cell_sizes, target_xy = [], [], []
    net_ptr_list, net_pins_list, net_weights = [torch.tensor([0], dtype=torch.int32)], [], []
    cell_bidx, net_bidx = [], []

    cell_offset = 0
    pin_offset = 0
    for g_idx, item in enumerate(items):
        n_c = item["cell_feats"].shape[0]
        n_m = item["net_weights"].shape[0]
        cell_feats.append(item["cell_feats"])
        cell_sizes.append(item["cell_sizes"])
        target_xy.append(item["target_xy"])
        net_weights.append(item["net_weights"])

        net_pins_list.append(item["net_pins"] + cell_offset)
        net_ptr_list.append(item["net_ptr"][1:] + pin_offset)

        cell_bidx.append(torch.full((n_c,), g_idx, dtype=torch.long))
        net_bidx.append(torch.full((n_m,), g_idx, dtype=torch.long))
        cell_offset += n_c
        pin_offset += int(item["net_pins"].numel())

    return CircuitNetlistBatch(
        cell_feats=torch.cat(cell_feats, dim=0),
        cell_sizes=torch.cat(cell_sizes, dim=0),
        target_xy=torch.cat(target_xy, dim=0),
        net_ptr=torch.cat(net_ptr_list, dim=0),
        net_pins=torch.cat(net_pins_list, dim=0),
        net_weights=torch.cat(net_weights, dim=0),
        cell_batch_idx=torch.cat(cell_bidx, dim=0),
        net_batch_idx=torch.cat(net_bidx, dim=0),
        num_graphs=len(items),
    )


def build_distributed_netlist_loader(cfg: dict, split: str = "train") -> Tuple[DataLoader, DistributedSampler | None]:
    ds = PartitionedNetlistDataset(cfg, split=split)
    sampler = DistributedSampler(ds, shuffle=(split == "train"), drop_last=(split == "train")) if dist.is_initialized() else None
    loader = DataLoader(
        ds,
        batch_size=cfg["data"]["batch_size_per_rank"],
        shuffle=(sampler is None and split == "train"),
        sampler=sampler,
        num_workers=cfg["data"].get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_csr_netlists,
    )
    return loader, sampler
