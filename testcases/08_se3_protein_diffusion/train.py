"""Distributed DDP + Self-Conditioning training loop for 08_se3_protein_diffusion."""

from __future__ import annotations

import argparse
import copy
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from data.distributed_structure_loader import build_protein_dataloader
from kernels.ipa_op import quat_to_rot_matrix
from losses.structure_geometry_loss import SE3StructureLoss
from models.se3_diffusion_net import SE3ProteinDiffusionNet


def corrupt_se3_frames(
    gt_rots: torch.Tensor,
    gt_trans: torch.Tensor,
    timesteps: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies VP-SDE translation noise and isotropic SO(3) tangent rotation perturbation."""
    bsz, n, _ = gt_trans.shape
    t = timesteps.view(bsz, 1, 1)
    noisy_trans = (1.0 - t) * gt_trans + t * torch.randn_like(gt_trans) * 10.0
    noisy_trans = noisy_trans * mask.unsqueeze(-1)

    axis_angle = torch.randn((bsz, n, 3), device=gt_rots.device) * (t * 1.25)
    ones = torch.ones((bsz, n, 1), device=gt_rots.device)
    noise_rot = quat_to_rot_matrix(torch.cat([ones, 0.5 * axis_angle], dim=-1))
    noisy_rots = torch.einsum("bnij,bnjk->bnik", gt_rots, noise_rot)
    return noisy_rots, noisy_trans


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SE(3) Protein Backbone Diffusion")
    parser.add_argument("--config", type=str, default="configs/se3_backbone_diff.yaml")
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

    model = SE3ProteinDiffusionNet(cfg["model"]).to(device)
    ema_model = copy.deepcopy(model).eval()
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    criterion = SE3StructureLoss(**cfg["loss"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    loader, sampler = build_protein_dataloader(cfg)
    os.makedirs(args.output_dir, exist_ok=True)

    step = 0
    epoch = 0
    while step < cfg["training"]["total_steps"]:
        sampler.set_epoch(epoch)
        epoch += 1
        model.train()
        for batch in loader:
            t0 = time.perf_counter()
            gt_rots = batch["gt_rots"].to(device, non_blocking=True)
            gt_trans = batch["gt_trans"].to(device, non_blocking=True)
            res_idx = batch["res_idx"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            bsz = gt_rots.size(0)
            timesteps = torch.empty(bsz, device=device).uniform_(
                cfg["diffusion"]["min_t"], cfg["diffusion"]["max_t"]
            )
            noisy_rots, noisy_trans = corrupt_se3_frames(gt_rots, gt_trans, timesteps, mask)

            # 50% self-conditioning recycle pass without gradients
            self_cond_trans = None
            if torch.rand(1).item() < cfg["model"]["self_conditioning_prob"]:
                with torch.no_grad():
                    self_cond_trans = model(noisy_rots, noisy_trans, res_idx, timesteps, mask)["pred_trans"].detach()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=cfg["training"]["bf16"] and device.type == "cuda",
            ):
                out = model(
                    noisy_rots, noisy_trans, res_idx, timesteps, mask, self_cond_trans=self_cond_trans
                )
                losses = criterion(
                    pred_rots=out["pred_rots"],
                    pred_trans=out["pred_trans"],
                    distogram_logits=out["distogram_logits"],
                    gt_rots=gt_rots,
                    gt_trans=gt_trans,
                    mask=mask,
                    timesteps=timesteps,
                )

            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
            optimizer.step()

            src = model.module if isinstance(model, DDP) else model
            with torch.no_grad():
                for pe, ps in zip(ema_model.parameters(), src.parameters()):
                    pe.data.mul_(cfg["training"]["ema_decay"]).add_(ps.data, alpha=1.0 - cfg["training"]["ema_decay"])

            step += 1
            if rank == 0 and step % cfg["training"]["log_interval"] == 0:
                ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"step={step:06d} batch_shape={tuple(mask.shape)} loss={losses['loss'].item():.4f} "
                    f"fape={losses['fape'].item():.4f} rot={losses['rot_loss'].item():.4f} "
                    f"clash={losses['clash'].item():.4f} {ms:.1f}ms"
                )
            if rank == 0 and step % cfg["training"]["checkpoint_interval"] == 0:
                torch.save(
                    {"step": step, "ema_model": ema_model.state_dict()},
                    os.path.join(args.output_dir, f"ema_step_{step:06d}.pt"),
                )
            if step >= cfg["training"]["total_steps"]:
                break

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
