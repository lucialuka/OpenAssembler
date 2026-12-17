from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from data.distributed_loader import build_distributed_tkg_loader
from losses.custom_loss import LorentzMarginHawkesLoss
from models.architecture import DualCurvatureTemporalKGForecaster


def init_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def move_batch_to_device(batch, device: torch.device):
    for field in batch.__dataclass_fields__:
        val = getattr(batch, field)
        if isinstance(val, torch.Tensor):
            setattr(batch, field, val.to(device, non_blocking=True))
    return batch


def train(cfg: dict) -> None:
    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"] + rank)

    model = DualCurvatureTemporalKGForecaster(cfg).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None, find_unused_parameters=False)

    # Separate learning rates for Riemannian tangent embeddings vs Euclidean transformer weights
    raw_model = model.module if isinstance(model, DDP) else model
    riemannian_params = list(raw_model.entity_tan_emb.parameters()) + [raw_model.log_curvature]
    riemannian_ids = {id(p) for p in riemannian_params}
    euclidean_params = [p for p in raw_model.parameters() if id(p) not in riemannian_ids]

    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(
        [
            {"params": euclidean_params, "lr": tcfg["lr"]},
            {"params": riemannian_params, "lr": tcfg["lr"] * tcfg["riemannian_lr_scale"], "weight_decay": 0.0},
        ],
        weight_decay=tcfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    lcfg = cfg["loss"]
    criterion = LorentzMarginHawkesLoss(
        geodesic_margin=lcfg["geodesic_margin"],
        adv_temperature=lcfg["adv_temperature"],
        quadrature_nodes=lcfg["hawkes_quadrature_nodes"],
        hawkes_weight=lcfg["hawkes_weight"],
        ricci_reg_weight=lcfg["ricci_reg_weight"],
    ).to(device)

    loader = build_distributed_tkg_loader(cfg, split="train")
    ckpt_dir = Path(tcfg["checkpoint_dir"])
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = tcfg["bf16"] and device.type == "cuda"
    best_loss = float("inf")

    for epoch in range(tcfg["epochs"]):
        loader.dataset.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        steps = 0

        for step, batch in enumerate(loader):
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch)
                losses = criterion(outputs, batch)

            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            optimizer.step()

            running_loss += float(losses["total"].item())
            steps += 1

            if rank == 0 and (step + 1) % tcfg["log_interval"] == 0:
                print(
                    f"[Epoch {epoch:02d} | Step {step + 1:04d}] "
                    f"total={losses['total'].item():.4f} rank={losses['ranking'].item():.4f} "
                    f"hawkes={losses['hawkes_nll'].item():.4f} |K|={raw_model.curvature_abs:.3f}"
                )

        scheduler.step()
        avg_loss = torch.tensor([running_loss / max(steps, 1)], device=device)
        if world_size > 1:
            dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)

        if rank == 0 and avg_loss.item() < best_loss:
            best_loss = avg_loss.item()
            torch.save(
                {"epoch": epoch, "model": raw_model.state_dict(), "config": cfg, "loss": best_loss},
                ckpt_dir / "best_ckpt.pt",
            )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    train(config)
