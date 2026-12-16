"""Distributed multi-modal camera + LiDAR sweep loader with CBGS and 3D geometric augmentation."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class CBGSDistributedSampler(DistributedSampler):
    """Class-Balanced Grouping and Sampling (CBGS) aware distributed sampler.

    Oversamples rare autonomous driving categories (e.g. trailers, motorcycles,
    construction vehicles) deterministically across DDP ranks.
    """

    def __init__(
        self,
        dataset: Dataset,
        sample_weights: List[float],
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 4207,
    ) -> None:
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=True, seed=seed)
        weights = np.asarray(sample_weights, dtype=np.float64)
        self.probs = weights / np.clip(weights.sum(), 1e-12, None)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        expanded = rng.choice(len(self.dataset), size=self.total_size, replace=True, p=self.probs)
        rank_indices = expanded[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices.tolist())


class MultiModalBEVDataset(Dataset):
    """Synchronized 6-camera + LiDAR + ego-pose + 3D GT boxes dataset."""

    def __init__(
        self,
        data_root: str,
        num_samples: int = 2048,
        num_cameras: int = 6,
        image_size: Tuple[int, int] = (256, 704),
        max_points: int = 16384,
        num_classes: int = 10,
        augment: bool = True,
        rot_range: Tuple[float, float] = (-0.3925, 0.3925),
        scale_range: Tuple[float, float] = (0.95, 1.05),
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.num_samples = num_samples
        self.num_cameras = num_cameras
        self.image_size = image_size
        self.max_points = max_points
        self.num_classes = num_classes
        self.augment = augment
        self.rot_range = rot_range
        self.scale_range = scale_range
        self.sample_weights = [1.0 + 0.5 * (i % 4 == 0) for i in range(num_samples)]

    def __len__(self) -> int:
        return self.num_samples

    def _apply_synchronized_bev_aug(
        self,
        points: np.ndarray,
        boxes_3d: np.ndarray,
        cam2ego: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = float(rng.uniform(*self.rot_range))
        scale = float(rng.uniform(*self.scale_range))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rot_mat = np.array(
            [
                [cos_t * scale, -sin_t * scale, 0.0],
                [sin_t * scale, cos_t * scale, 0.0],
                [0.0, 0.0, scale],
            ],
            dtype=np.float32,
        )
        points[:, :3] = points[:, :3] @ rot_mat.T

        if boxes_3d.shape[0] > 0:
            boxes_3d[:, :3] = boxes_3d[:, :3] @ rot_mat.T
            boxes_3d[:, 3:6] *= scale
            boxes_3d[:, 6] += theta
            # Rotate vx, vy velocity vector in BEV plane
            vx, vy = boxes_3d[:, 7].copy(), boxes_3d[:, 8].copy()
            boxes_3d[:, 7] = (cos_t * vx - sin_t * vy) * scale
            boxes_3d[:, 8] = (sin_t * vx + cos_t * vy) * scale

        aug_4x4 = np.eye(4, dtype=np.float32)
        aug_4x4[:3, :3] = rot_mat
        cam2ego = np.einsum("ij,njk->nik", aug_4x4, cam2ego)
        return points, boxes_3d, cam2ego

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(idx + 10007)
        h, w = self.image_size

        # Load preprocessed sweep if available on disk; otherwise generate calibrated synthetic scene
        sweep_path = os.path.join(self.data_root, f"sweep_{idx:06d}.npz")
        if os.path.exists(sweep_path):
            raw = np.load(sweep_path)
            images = raw["images"].astype(np.float32)
            points = raw["points"].astype(np.float32)
            cam2ego = raw["cam2ego"].astype(np.float32)
            intrinsics = raw["intrinsics"].astype(np.float32)
            boxes_3d = raw["boxes_3d"].astype(np.float32)
            labels = raw["labels"].astype(np.int64)
            ego_delta = raw["ego_delta"].astype(np.float32)
        else:
            images = rng.normal(0.0, 0.5, size=(self.num_cameras, 3, h, w)).astype(np.float32)
            n_pts = int(rng.integers(self.max_points // 2, self.max_points))
            xyz = rng.uniform([-50.0, -50.0, -4.5], [50.0, 50.0, 2.5], size=(n_pts, 3))
            intensity_ts = rng.uniform(0.0, 1.0, size=(n_pts, 2))
            points = np.concatenate([xyz, intensity_ts], axis=-1).astype(np.float32)

            cam2ego = np.repeat(np.eye(4, dtype=np.float32)[None, ...], self.num_cameras, axis=0)
            for c in range(self.num_cameras):
                yaw = (2.0 * math.pi * c) / self.num_cameras
                cam2ego[c, 0, 0] = math.cos(yaw)
                cam2ego[c, 0, 1] = -math.sin(yaw)
                cam2ego[c, 1, 0] = math.sin(yaw)
                cam2ego[c, 1, 1] = math.cos(yaw)
                cam2ego[c, 2, 3] = 1.6

            intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, ...], self.num_cameras, axis=0)
            intrinsics[:, 0, 0] = 620.0
            intrinsics[:, 1, 1] = 620.0
            intrinsics[:, 0, 2] = w * 0.5
            intrinsics[:, 1, 2] = h * 0.5

            n_boxes = int(rng.integers(4, 24))
            # [x, y, z, dx, dy, dz, yaw, vx, vy]
            boxes_3d = np.zeros((n_boxes, 9), dtype=np.float32)
            boxes_3d[:, :2] = rng.uniform(-45.0, 45.0, size=(n_boxes, 2))
            boxes_3d[:, 2] = rng.uniform(-1.5, 0.5, size=(n_boxes,))
            boxes_3d[:, 3:6] = rng.uniform([1.5, 0.7, 1.2], [5.0, 2.4, 2.6], size=(n_boxes, 3))
            boxes_3d[:, 6] = rng.uniform(-math.pi, math.pi, size=(n_boxes,))
            boxes_3d[:, 7:9] = rng.uniform(-8.0, 8.0, size=(n_boxes, 2))
            labels = rng.integers(0, self.num_classes, size=(n_boxes,), dtype=np.int64)
            ego_delta = np.array([0.8, 0.02, 0.01], dtype=np.float32)  # [dx, dy, dyaw]

        if self.augment:
            points, boxes_3d, cam2ego = self._apply_synchronized_bev_aug(
                points, boxes_3d, cam2ego, rng
            )

        return {
            "images": torch.from_numpy(images),
            "points": torch.from_numpy(points),
            "cam2ego": torch.from_numpy(cam2ego),
            "intrinsics": torch.from_numpy(intrinsics),
            "gt_boxes": torch.from_numpy(boxes_3d),
            "gt_labels": torch.from_numpy(labels),
            "ego_delta": torch.from_numpy(ego_delta),
        }


def multimodal_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Packs fixed-shape camera tensors alongside ragged point clouds and GT box lists."""
    return {
        "images": torch.stack([b["images"] for b in batch], dim=0),
        "cam2ego": torch.stack([b["cam2ego"] for b in batch], dim=0),
        "intrinsics": torch.stack([b["intrinsics"] for b in batch], dim=0),
        "ego_delta": torch.stack([b["ego_delta"] for b in batch], dim=0),
        "points": [b["points"] for b in batch],
        "gt_boxes": [b["gt_boxes"] for b in batch],
        "gt_labels": [b["gt_labels"] for b in batch],
    }


def build_bev_dataloader(cfg: dict, data_root: str, is_train: bool = True) -> Tuple[DataLoader, Any]:
    dataset = MultiModalBEVDataset(
        data_root=data_root,
        num_cameras=cfg["sensor_rig"]["num_cameras"],
        image_size=tuple(cfg["sensor_rig"]["image_size"]),
        max_points=cfg["sensor_rig"]["max_points_per_sweep"],
        num_classes=cfg["model"]["num_classes"],
        augment=is_train,
        rot_range=tuple(cfg["data"]["bev_rot_range"]),
        scale_range=tuple(cfg["data"]["bev_scale_range"]),
    )
    if dist.is_initialized():
        sampler = (
            CBGSDistributedSampler(dataset, dataset.sample_weights, seed=cfg["data"]["seed"])
            if is_train and cfg["data"]["use_cbgs"]
            else DistributedSampler(dataset, shuffle=is_train)
        )
    else:
        sampler = None

    loader = DataLoader(
        dataset,
        batch_size=cfg["data"]["batch_size_per_gpu"],
        shuffle=(sampler is None and is_train),
        sampler=sampler,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=multimodal_collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train,
    )
    return loader, sampler
