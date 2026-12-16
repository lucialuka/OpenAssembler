"""Distributed DDP + SyncBatchNorm + EMA training pipeline for 07_bev_fusion_autonomous."""

from __future__ import annotations

import argparse
import copy
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from data.distributed_multimodal_loader import build_bev_dataloader
from losses.detection_3d_loss import BEVPerceptionLoss
from models.bev_fusion_net import BEVFusionNet


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    src = model.module if isinstance(model, DDP) else model
    for p_ema, p_src in zip(ema_model.parameters(), src.parameters()):
        p_ema.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BEVFusion 3D Perception")
    parser.add_argument("--config", type=str, default="configs/bev_fusion_large.yaml")
    parser.add_argument("--data-root", type=str, default="./nuscenes_processed")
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

    model = BEVFusionNet(cfg).to(device)
    if distributed and cfg["training"]["sync_bn"] and device.type == "cuda":
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    ema_model = copy.deepcopy(model).eval()
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    criterion = BEVPerceptionLoss(
        num_classes=cfg["model"]["num_classes"],
        cls_weight=cfg["loss"]["cls_weight"],
        box_l1_weight=cfg["loss"]["box_l1_weight"],
        giou_3d_weight=cfg["loss"]["giou_3d_weight"],
        velocity_weight=cfg["loss"]["velocity_weight"],
        depth_bce_weight=cfg["loss"]["depth_bce_weight"],
        focal_alpha=cfg["loss"]["focal_alpha"],
        focal_gamma=cfg["loss"]["focal_gamma"],
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["training"]["amp_fp16"] and device.type == "cuda")
    loader, sampler = build_bev_dataloader(cfg, args.data_root, is_train=True)
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(cfg["training"]["epochs"]):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        model.train()
        prev_bev = None

        for step, batch in enumerate(loader):
            t0 = time.perf_counter()
            images = batch["images"].to(device, non_blocking=True)
            cam2ego = batch["cam2ego"].to(device, non_blocking=True)
            intrinsics = batch["intrinsics"].to(device, non_blocking=True)
            ego_delta = batch["ego_delta"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=cfg["training"]["amp_fp16"] and device.type == "cuda",
            ):
                out = model(
                    images=images,
                    points=batch["points"],
                    cam2ego=cam2ego,
                    intrinsics=intrinsics,
                    ego_delta=ego_delta,
                    prev_bev=prev_bev,
                )
                losses = criterion(
                    pred_logits=out["pred_logits"],
                    pred_boxes=out["pred_boxes"],
                    depth_logits=out["depth_logits"],
                    gt_labels_list=batch["gt_labels"],
                    gt_boxes_list=batch["gt_boxes"],
                )

            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()

            update_ema(ema_model, model, decay=cfg["training"]["ema_decay"])
            prev_bev = out["bev_features"]

            if rank == 0 and (step + 1) % cfg["training"]["log_interval"] == 0:
                ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"epoch={epoch + 1:02d} step={step + 1:04d} loss={losses['loss'].item():.4f} "
                    f"cls={losses['cls_loss'].item():.4f} giou={losses['giou_loss'].item():.4f} "
                    f"vel={losses['vel_loss'].item():.4f} {ms:.1f}ms/iter"
                )

        if rank == 0:
            ckpt = os.path.join(args.output_dir, f"ema_epoch_{epoch + 1:02d}.pt")
            torch.save({"epoch": epoch + 1, "ema_model": ema_model.state_dict()}, ckpt)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
