from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from data.distributed_loader import build_distributed_bci_loader
from losses.custom_loss import RiemannianCORALContrastiveLoss
from models.architecture import RiemannianEEGfNIRSBCIDecoder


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

    model = RiemannianEEGfNIRSBCIDecoder(cfg).to(device)
    if world > 1:
        model = DDP(model, device_ids=[local] if torch.cuda.is_available() else None)
    raw = model.module if isinstance(model, DDP) else model

    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    criterion = RiemannianCORALContrastiveLoss(cfg).to(device)

    train_loader, train_sampler = build_distributed_bci_loader(cfg, split="train")
    val_loader, _ = build_distributed_bci_loader(cfg, split="val")

    ckpt_dir = Path(tcfg["checkpoint_dir"])
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    for epoch in range(tcfg["epochs"]):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        # Smoothly ramp GRL adversarial coefficient (DANN schedule)
        p = epoch / max(tcfg["epochs"] - 1, 1)
        grl_lambda = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0

        for batch in train_loader:
            for field in batch.__dataclass_fields__:
                v = getattr(batch, field)
                if isinstance(v, torch.Tensor):
                    setattr(batch, field, v.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            out = model(batch, grl_lambda=grl_lambda)
            losses = criterion(out, batch)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            optimizer.step()

        scheduler.step()

        # Distributed validation accuracy
        model.eval()
        correct = torch.tensor(0.0, device=device)
        total = torch.tensor(0.0, device=device)
        with torch.inference_mode():
            for batch in val_loader:
                for field in batch.__dataclass_fields__:
                    v = getattr(batch, field)
                    if isinstance(v, torch.Tensor):
                        setattr(batch, field, v.to(device, non_blocking=True))
                out = model(batch, grl_lambda=0.0)
                correct += (out["logits"].argmax(dim=-1) == batch.label).float().sum()
                total += float(batch.label.numel())
        if world > 1:
            dist.all_reduce(correct)
            dist.all_reduce(total)
        acc = (correct / total.clamp(min=1.0)).item()
        if rank == 0:
            print(f"[Epoch {epoch:02d}] val_acc={acc:.4f} grl={grl_lambda:.3f}")
            if acc >= best_acc:
                best_acc = acc
                torch.save({"model": raw.state_dict(), "config": cfg, "val_acc": best_acc}, ckpt_dir / "bci_best.pt")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        train(yaml.safe_load(f))
