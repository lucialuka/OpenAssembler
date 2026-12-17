from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from data.distributed_loader import build_distributed_scene_loader
from losses.custom_loss import PhotometricDepthAnisotropyLoss
from models.architecture import DynamicVoxelGaussianSLAM


def setup_ddp() -> tuple[int, int, int]:
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def train(cfg: dict) -> None:
    rank, world, local = setup_ddp()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"] + rank)

    model = DynamicVoxelGaussianSLAM(cfg).to(device)
    if world > 1:
        model = DDP(model, device_ids=[local] if torch.cuda.is_available() else None)
    raw = model.module if isinstance(model, DDP) else model

    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(
        [
            {"params": [raw.means3d, raw.log_scales, raw.quats, raw.sh_dc, raw.raw_opacity], "lr": tcfg["lr_gaussians"]},
            {"params": list(raw.voxel_encoder.parameters()) + list(raw.hexplane.parameters()), "lr": tcfg["lr_hexplane"]},
            {"params": raw.pose_refiner.parameters(), "lr": tcfg["lr_pose"]},
        ]
    )
    criterion = PhotometricDepthAnisotropyLoss(cfg).to(device)
    loader, sampler = build_distributed_scene_loader(cfg)

    ckpt_dir = Path(tcfg["checkpoint_dir"])
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(tcfg["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        for chunk in loader:
            for field in chunk.__dataclass_fields__:
                v = getattr(chunk, field)
                if isinstance(v, torch.Tensor):
                    setattr(chunk, field, v.to(device, non_blocking=True))

            optimizer.zero_grad(set_to_none=True)
            out = model(chunk)
            losses = criterion(out)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            optimizer.step()

            # Adaptive low-opacity splat reset/re-seeding in place
            global_step += 1
            if global_step % tcfg["densify_every_steps"] == 0:
                with torch.no_grad():
                    dead = torch.sigmoid(raw.raw_opacity) < tcfg["prune_opacity_thresh"]
                    if dead.any():
                        raw.means3d.data[dead] = torch.randn_like(raw.means3d.data[dead]) * 0.5 + torch.tensor([0.0, 0.0, 3.5], device=device)
                        raw.raw_opacity.data[dead] = -1.0

            if rank == 0 and global_step % 20 == 0:
                print(
                    f"[Epoch {epoch:02d} | Step {global_step:05d}] "
                    f"total={losses['total'].item():.4f} photo={losses['photo'].item():.4f} depth={losses['depth'].item():.4f}"
                )

    if rank == 0:
        torch.save({"model": raw.state_dict(), "config": cfg}, ckpt_dir / "slam_final.pt")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        train(yaml.safe_load(f))
