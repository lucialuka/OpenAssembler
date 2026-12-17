from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from data.distributed_loader import build_distributed_geotile_loader
from losses.custom_loss import SpectralAngleComplexCoherenceLoss
from models.architecture import CrossSensorEarthFoundationModel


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

    model = CrossSensorEarthFoundationModel(cfg).to(device)
    if world > 1:
        model = DDP(model, device_ids=[local] if torch.cuda.is_available() else None)
    raw = model.module if isinstance(model, DDP) else model

    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    criterion = SpectralAngleComplexCoherenceLoss(cfg).to(device)
    loader, sampler = build_distributed_geotile_loader(cfg, split="train")

    ckpt_dir = Path(tcfg["checkpoint_dir"])
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = tcfg["bf16"] and device.type == "cuda"
    for epoch in range(tcfg["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        for step, batch in enumerate(loader):
            for field in batch.__dataclass_fields__:
                v = getattr(batch, field)
                if isinstance(v, torch.Tensor):
                    setattr(batch, field, v.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(batch)
                losses = criterion(out, batch)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            optimizer.step()

            if rank == 0 and (step + 1) % 10 == 0:
                print(
                    f"[Epoch {epoch:02d} | Step {step + 1:03d}] "
                    f"total={losses['total'].item():.4f} seg={losses['seg_focal'].item():.4f} "
                    f"SAM={losses['sam_rad'].item():.4f}rad"
                )
        scheduler.step()

    if rank == 0:
        torch.save({"model": raw.state_dict(), "config": cfg}, ckpt_dir / "eo_foundation_best.pt")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        train(yaml.safe_load(f))
