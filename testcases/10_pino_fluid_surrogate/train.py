"""Distributed DDP training with curriculum autoregressive pushforward unrolling for 10_pino_fluid_surrogate."""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from data.distributed_pde_loader import build_pde_dataloader
from losses.physics_sobolev_loss import PhysicsInformedSobolevLoss
from models.hybrid_fno_meshnet import HybridFNOMeshNet3D


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid FNO + MeshGraphNet 3D PDE Surrogate")
    parser.add_argument("--config", type=str, default="configs/pino_3d_ns.yaml")
    parser.add_argument("--data-dir", type=str, default="./ns3d_zarr")
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
    else:
        rank = 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = HybridFNOMeshNet3D(cfg).to(device)
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    criterion = PhysicsInformedSobolevLoss(
        dt=cfg["pde"]["dt"],
        dx=cfg["pde"]["dx"],
        **cfg["loss"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    loader, dataset, sampler = build_pde_dataloader(cfg, args.data_dir, rollout_horizon=1)
    os.makedirs(args.output_dir, exist_ok=True)

    max_horizon = cfg["training"]["max_pushforward_steps"]
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        # Curriculum schedule gradually increases autoregressive unrolling from 1 -> max_horizon
        horizon = min(max_horizon, 1 + (epoch - 1) // max(1, cfg["training"]["epochs"] // max_horizon))
        dataset.set_rollout_horizon(horizon)
        if sampler is not None:
            sampler.set_epoch(epoch)

        model.train()
        for step, batch in enumerate(loader, start=1):
            t0 = time.perf_counter()
            init_field = batch["init_field"].to(device, non_blocking=True)
            target_fields = batch["target_fields"].to(device, non_blocking=True)
            reynolds = batch["reynolds"].to(device, non_blocking=True)
            mesh_pos = batch["mesh_pos"].to(device, non_blocking=True)
            edge_index = batch["edge_index"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_rollout = model(
                init_field=init_field,
                reynolds=reynolds,
                mesh_pos=mesh_pos,
                edge_index=edge_index,
                rollout_steps=horizon,
            )
            losses = criterion(init_field, pred_rollout, target_fields, reynolds)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
            optimizer.step()

            if rank == 0 and step % cfg["training"]["log_interval"] == 0:
                ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"epoch={epoch:03d} horizon={horizon} step={step:04d} loss={losses['loss'].item():.4f} "
                    f"rel_l2={losses['rel_l2'].item():.4f} div={losses['div_loss'].item():.5f} "
                    f"mom={losses['momentum'].item():.4f} {ms:.1f}ms"
                )

        scheduler.step()
        if rank == 0 and (epoch % 10 == 0 or epoch == cfg["training"]["epochs"]):
            state = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            torch.save(
                {"epoch": epoch, "model": state},
                os.path.join(args.output_dir, f"epoch_{epoch:03d}.pt"),
            )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
