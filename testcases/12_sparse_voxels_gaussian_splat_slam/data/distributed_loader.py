from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


@dataclass
class RGBDIMUChunk:
    rgb: torch.Tensor            # [B, T, 3, H, W]
    depth: torch.Tensor          # [B, T, 1, H, W]
    timestamps: torch.Tensor     # [B, T] normalized in [0, 1]
    intrinsics: torch.Tensor     # [B, 3, 3]
    init_poses: torch.Tensor     # [B, T, 4, 4] noisy odometry SE(3)
    imu_delta_pose: torch.Tensor # [B, T-1, 6] pre-integrated se(3) twists
    scene_ids: torch.Tensor      # [B]


class SpatiallyPartitionedSceneDataset(Dataset):
    """
    Distributed RGB-D + IMU sequence chunk dataset.
    Each chunk contains temporally contiguous frames with pre-integrated IMU twist
    measurements and calibrated pinhole intrinsics for multi-GPU SLAM optimization.
    """

    def __init__(
        self,
        scene_root: str,
        image_height: int,
        image_width: int,
        chunk_frames: int = 16,
        num_virtual_chunks: int = 128,
        seed: int = 108,
    ) -> None:
        self.scene_root = Path(scene_root)
        self.h = image_height
        self.w = image_width
        self.t = chunk_frames
        self.seed = seed
        self.chunk_files = sorted(self.scene_root.glob("chunk_*.pt")) if self.scene_root.exists() else []
        self.length = len(self.chunk_files) if self.chunk_files else num_virtual_chunks

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        if idx < len(self.chunk_files):
            return torch.load(self.chunk_files[idx], map_location="cpu", weights_only=True)

        gen = torch.Generator().manual_seed(self.seed + idx * 73)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.h),
            torch.linspace(-1.0, 1.0, self.w),
            indexing="ij",
        )
        ts = torch.linspace(0.0, 1.0, self.t)

        # Synthetic dynamic corridor + moving foreground sphere with consistent depth
        rgb_frames = []
        depth_frames = []
        poses = []
        for frame_i in range(self.t):
            phase = float(ts[frame_i]) * 1.5
            cx = 0.35 * torch.sin(torch.tensor(phase))
            dist_sq = (xx - cx) ** 2 + yy ** 2
            fg = (dist_sq < 0.14).float()
            r = 0.25 + 0.55 * fg + 0.15 * torch.cos(xx * 3.0 + phase)
            g = 0.30 + 0.35 * (1.0 - fg) + 0.10 * torch.sin(yy * 4.0)
            b = 0.45 + 0.30 * fg
            rgb = torch.stack([r, g, b], dim=0).clamp(0.0, 1.0)
            depth = (4.5 - 2.2 * fg + 0.4 * yy).unsqueeze(0).clamp(0.4, 12.0)

            pose = torch.eye(4)
            pose[0, 3] = 0.25 * float(ts[frame_i])
            pose[2, 3] = -0.15 * float(ts[frame_i])
            rgb_frames.append(rgb)
            depth_frames.append(depth)
            poses.append(pose)

        intrinsics = torch.tensor(
            [[self.w * 0.9, 0.0, self.w * 0.5], [0.0, self.w * 0.9, self.h * 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        imu_twists = torch.randn((self.t - 1, 6), generator=gen) * 0.015
        imu_twists[:, 0] += 0.25 / max(self.t - 1, 1)

        return {
            "rgb": torch.stack(rgb_frames, dim=0),
            "depth": torch.stack(depth_frames, dim=0),
            "timestamps": ts,
            "intrinsics": intrinsics,
            "init_poses": torch.stack(poses, dim=0),
            "imu_delta_pose": imu_twists,
            "scene_id": idx % 8,
        }


def collate_slam_chunks(items: List[dict]) -> RGBDIMUChunk:
    return RGBDIMUChunk(
        rgb=torch.stack([x["rgb"] for x in items], dim=0),
        depth=torch.stack([x["depth"] for x in items], dim=0),
        timestamps=torch.stack([x["timestamps"] for x in items], dim=0),
        intrinsics=torch.stack([x["intrinsics"] for x in items], dim=0),
        init_poses=torch.stack([x["init_poses"] for x in items], dim=0),
        imu_delta_pose=torch.stack([x["imu_delta_pose"] for x in items], dim=0),
        scene_ids=torch.tensor([x["scene_id"] for x in items], dtype=torch.long),
    )


def build_distributed_scene_loader(cfg: dict) -> Tuple[DataLoader, DistributedSampler | None]:
    dcfg = cfg["data"]
    ds = SpatiallyPartitionedSceneDataset(
        scene_root=dcfg["scene_root"],
        image_height=dcfg["image_height"],
        image_width=dcfg["image_width"],
        chunk_frames=dcfg["chunk_frames"],
        seed=cfg["seed"],
    )
    sampler = DistributedSampler(ds, shuffle=True, drop_last=True) if dist.is_initialized() else None
    loader = DataLoader(
        ds,
        batch_size=dcfg["batch_size_per_rank"],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=dcfg.get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_slam_chunks,
    )
    return loader, sampler
