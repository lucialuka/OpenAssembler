"""Distributed quadratic-memory-aware dynamic batch loader for SE(3) protein backbones."""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler


class DistributedQuadraticBatchSampler(Sampler[List[int]]):
    """Groups variable-length chains into batches where sum(L_i^2) <= max_quadratic_tokens.

    Crucial for Pairformer / IPA workloads whose activation footprint scales as O(B * L^2).
    Guarantees every DDP rank receives an identical number of batches per epoch.
    """

    def __init__(
        self,
        lengths: List[int],
        max_quadratic_tokens: int = 180000,
        seed: int = 4208,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ) -> None:
        self.lengths = lengths
        self.max_quadratic_tokens = max_quadratic_tokens
        self.seed = seed
        self.rank = rank if rank is not None else (dist.get_rank() if dist.is_initialized() else 0)
        self.world_size = (
            world_size
            if world_size is not None
            else (dist.get_world_size() if dist.is_initialized() else 1)
        )
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_global_batches(self) -> List[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        # Sort by noisy length to keep batches tight while randomizing across epochs
        noisy_order = sorted(
            range(len(self.lengths)),
            key=lambda i: self.lengths[i] + float(rng.normal(0.0, 8.0)),
        )
        batches: List[List[int]] = []
        current: List[int] = []
        cur_max_len = 0

        for idx in noisy_order:
            l_i = self.lengths[idx]
            cand_max = max(cur_max_len, l_i)
            cand_cost = (len(current) + 1) * (cand_max * cand_max)
            if current and cand_cost > self.max_quadratic_tokens:
                batches.append(current)
                current = [idx]
                cur_max_len = l_i
            else:
                current.append(idx)
                cur_max_len = cand_max
        if current:
            batches.append(current)

        rng.shuffle(batches)
        usable = (len(batches) // self.world_size) * self.world_size
        return batches[:usable]

    def __iter__(self) -> Iterator[List[int]]:
        all_batches = self._build_global_batches()
        return iter(all_batches[self.rank :: self.world_size])

    def __len__(self) -> int:
        return len(self._build_global_batches()) // self.world_size


class ProteinBackboneDataset(Dataset):
    """Generates or loads residue rigid frames (R in SO(3), t in R^3) and sequence indices."""

    def __init__(
        self,
        num_chains: int = 1024,
        min_len: int = 64,
        max_len: int = 256,
        seed: int = 4208,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.lengths = rng.integers(min_len, max_len + 1, size=num_chains).tolist()

    def __len__(self) -> int:
        return len(self.lengths)

    def _build_helical_backbone(self, length: int, seed: int) -> Dict[str, torch.Tensor]:
        """Constructs physically plausible idealized alpha-helical/loop SE(3) rigid frames."""
        rng = np.random.default_rng(seed)
        t = np.zeros((length, 3), dtype=np.float32)
        rots = np.zeros((length, 3, 3), dtype=np.float32)

        # Ideal Ca-Ca spacing ~3.8 Angstroms along a perturbed 3D space curve
        phase = float(rng.uniform(0, 2 * math.pi))
        for i in range(length):
            angle = i * 1.74 + phase
            radius = 2.3 + 0.4 * math.sin(i * 0.15)
            t[i] = np.array(
                [radius * math.cos(angle), radius * math.sin(angle), i * 1.52],
                dtype=np.float32,
            )
            # Local Frenet-Serret orthonormal triad in SO(3)
            u = np.array([-math.sin(angle), math.cos(angle), 0.3], dtype=np.float32)
            u /= np.linalg.norm(u) + 1e-8
            v = np.array([-math.cos(angle), -math.sin(angle), 0.0], dtype=np.float32)
            v -= np.dot(v, u) * u
            v /= np.linalg.norm(v) + 1e-8
            w = np.cross(u, v)
            rots[i] = np.stack([u, v, w], axis=-1)

        t -= t.mean(axis=0, keepdims=True)
        res_idx = np.arange(length, dtype=np.int64)
        return {
            "gt_rots": torch.from_numpy(rots),
            "gt_trans": torch.from_numpy(t),
            "res_idx": torch.from_numpy(res_idx),
            "length": length,
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._build_helical_backbone(self.lengths[idx], seed=idx * 31 + 17)


def pad_protein_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    max_len = max(int(item["length"]) for item in batch)

    gt_rots = torch.eye(3).view(1, 1, 3, 3).repeat(bsz, max_len, 1, 1)
    gt_trans = torch.zeros((bsz, max_len, 3), dtype=torch.float32)
    res_idx = torch.zeros((bsz, max_len), dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.float32)

    for b, item in enumerate(batch):
        n = int(item["length"])
        gt_rots[b, :n] = item["gt_rots"]
        gt_trans[b, :n] = item["gt_trans"]
        res_idx[b, :n] = item["res_idx"]
        mask[b, :n] = 1.0

    return {
        "gt_rots": gt_rots,
        "gt_trans": gt_trans,
        "res_idx": res_idx,
        "mask": mask,
    }


def build_protein_dataloader(cfg: dict) -> tuple[DataLoader, DistributedQuadraticBatchSampler]:
    dataset = ProteinBackboneDataset(
        num_chains=1024,
        min_len=cfg["data"]["min_chain_len"],
        max_len=cfg["data"]["max_chain_len"],
        seed=cfg["data"]["seed"],
    )
    sampler = DistributedQuadraticBatchSampler(
        lengths=dataset.lengths,
        max_quadratic_tokens=cfg["data"]["max_quadratic_tokens_per_gpu"],
        seed=cfg["data"]["seed"],
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=pad_protein_batch,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, sampler
