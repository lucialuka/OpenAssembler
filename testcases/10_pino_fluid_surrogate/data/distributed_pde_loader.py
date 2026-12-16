"""Distributed spatiotemporal PDE trajectory loader with curriculum rollout horizon."""

from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class DistributedNavierStokesDataset(Dataset):
    """Loads or synthesizes 3D Taylor-Green / vortex-tube PDE rollouts + obstacle surface mesh."""

    def __init__(
        self,
        data_dir: str,
        num_trajectories: int = 256,
        grid_shape: Tuple[int, int, int] = (32, 32, 32),
        num_mesh_nodes: int = 256,
        k_neighbors: int = 8,
        reynolds_range: Tuple[float, float] = (200.0, 4000.0),
        dt: float = 0.05,
        rollout_horizon: int = 2,
        seed: int = 4210,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.num_trajectories = num_trajectories
        self.grid_shape = grid_shape
        self.num_mesh_nodes = num_mesh_nodes
        self.k_neighbors = k_neighbors
        self.reynolds_range = reynolds_range
        self.dt = dt
        self.rollout_horizon = rollout_horizon
        self.seed = seed

        # Precompute shared normalized 3D grid coordinates and obstacle surface mesh topology
        nx, ny, nz = grid_shape
        xs = np.linspace(0.0, 2.0 * math.pi, nx, endpoint=False, dtype=np.float32)
        ys = np.linspace(0.0, 2.0 * math.pi, ny, endpoint=False, dtype=np.float32)
        zs = np.linspace(0.0, 2.0 * math.pi, nz, endpoint=False, dtype=np.float32)
        self.gx, self.gy, self.gz = np.meshgrid(xs, ys, zs, indexing="ij")

        # Fibonacci sphere surface mesh representing an immersed bluff body inside the fluid domain
        indices = np.arange(num_mesh_nodes, dtype=np.float32) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / num_mesh_nodes)
        theta = math.pi * (1.0 + 5.0 ** 0.5) * indices
        radius = 0.22
        mx = 0.5 + radius * np.sin(phi) * np.cos(theta)
        my = 0.5 + radius * np.sin(phi) * np.sin(theta)
        mz = 0.5 + radius * np.cos(phi)
        self.mesh_pos = np.stack([mx, my, mz], axis=-1).astype(np.float32)  # [M, 3] in [0, 1]

        # Build k-NN directed edges on the surface mesh
        diff = self.mesh_pos[:, None, :] - self.mesh_pos[None, :, :]
        dist_sq = (diff ** 2).sum(axis=-1)
        np.fill_diagonal(dist_sq, np.inf)
        nbrs = np.argsort(dist_sq, axis=-1)[:, :k_neighbors]
        src = np.repeat(np.arange(num_mesh_nodes, dtype=np.int64), k_neighbors)
        dst = nbrs.reshape(-1).astype(np.int64)
        self.edge_index = np.stack([src, dst], axis=0)  # [2, E]

    def set_rollout_horizon(self, horizon: int) -> None:
        self.rollout_horizon = max(1, horizon)

    def __len__(self) -> int:
        return self.num_trajectories

    def _taylor_green_state(self, t: float, nu: float, amp: float, phase: float) -> np.ndarray:
        """Analytic divergence-free 3D Taylor-Green vortex + advected thermal scalar."""
        decay = math.exp(-2.0 * nu * t)
        x = self.gx + phase
        y = self.gy - 0.5 * phase
        z = self.gz
        u = amp * decay * np.sin(x) * np.cos(y) * np.cos(z)
        v = -amp * decay * np.cos(x) * np.sin(y) * np.cos(z)
        w = np.zeros_like(u)
        p = (amp * amp * decay * decay / 16.0) * (np.cos(2.0 * x) + np.cos(2.0 * y)) * (np.cos(2.0 * z) + 2.0)
        temp = 0.5 * decay * np.sin(x + y) * np.cos(z)
        return np.stack([u, v, w, p, temp], axis=0).astype(np.float32)  # [5, Nx, Ny, Nz]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 193)
        npz_path = os.path.join(self.data_dir, f"traj_{idx:05d}.npz")
        if os.path.exists(npz_path):
            raw = np.load(npz_path)
            frames = raw["fields"][: self.rollout_horizon + 1].astype(np.float32)
            reynolds = float(raw["reynolds"])
        else:
            reynolds = float(rng.uniform(*self.reynolds_range))
            nu = 1.0 / reynolds
            amp = float(rng.uniform(0.8, 1.4))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            t0 = float(rng.uniform(0.0, 1.0))
            frames = np.stack(
                [self._taylor_green_state(t0 + k * self.dt, nu, amp, phase) for k in range(self.rollout_horizon + 1)],
                axis=0,
            )

        return {
            "init_field": torch.from_numpy(frames[0]),  # [5, Nx, Ny, Nz]
            "target_fields": torch.from_numpy(frames[1:]),  # [K, 5, Nx, Ny, Nz]
            "reynolds": torch.tensor([reynolds], dtype=torch.float32),
            "mesh_pos": torch.from_numpy(self.mesh_pos),
            "edge_index": torch.from_numpy(self.edge_index),
        }


def build_pde_dataloader(
    cfg: dict, data_dir: str, rollout_horizon: int = 1
) -> Tuple[DataLoader, DistributedNavierStokesDataset, Optional[DistributedSampler]]:
    dataset = DistributedNavierStokesDataset(
        data_dir=data_dir,
        num_trajectories=cfg["data"]["num_trajectories"],
        grid_shape=tuple(cfg["pde"]["grid_shape"]),
        num_mesh_nodes=cfg["pde"]["num_mesh_nodes"],
        k_neighbors=cfg["pde"]["mesh_k_neighbors"],
        reynolds_range=tuple(cfg["pde"]["reynolds_range"]),
        dt=cfg["pde"]["dt"],
        rollout_horizon=rollout_horizon,
        seed=cfg["data"]["seed"],
    )
    sampler = DistributedSampler(dataset, shuffle=True) if dist.is_initialized() else None
    loader = DataLoader(
        dataset,
        batch_size=cfg["data"]["batch_size_per_gpu"],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    return loader, dataset, sampler
