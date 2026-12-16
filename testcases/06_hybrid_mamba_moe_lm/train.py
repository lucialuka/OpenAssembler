"""Distributed FSDP + BF16 training pipeline for 06_hybrid_mamba_moe_lm."""

from __future__ import annotations

import argparse
import functools
import math
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from data.distributed_shard_loader import AsyncCudaPrefetcher, build_distributed_dataloader
from losses.moe_auxiliary_losses import HybridMoELoss
from models.hybrid_mamba_moe import HybridBlock, HybridMambaMoELM


def setup_distributed() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        return rank, world_size, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, device


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid Mamba-2 + MoE Language Model")
    parser.add_argument("--config", type=str, default="configs/train_7b_hybrid.yaml")
    parser.add_argument("--data-dir", type=str, default="./shards")
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    rank, world_size, device = setup_distributed()
    torch.manual_seed(cfg["data"]["seed"] + rank)

    model = HybridMambaMoELM(cfg["model"]).to(device)
    if world_size > 1 and device.type == "cuda":
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        )
        wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={HybridBlock},
        )
        model = FSDP(
            model,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp_policy,
            sharding_strategy=ShardingStrategy.HYBRID_SHARD,
            device_id=device,
        )

    criterion = HybridMoELoss(
        num_experts=cfg["model"]["num_experts"],
        aux_balance_weight=cfg["loss"]["aux_balance_weight"],
        router_z_loss_weight=cfg["loss"]["router_z_loss_weight"],
        mtp_weight=cfg["loss"]["mtp_weight"],
        mtp_temperature=cfg["loss"]["mtp_temperature"],
        label_smoothing=cfg["loss"]["label_smoothing"],
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=cfg["training"]["weight_decay"],
    )

    loader = build_distributed_dataloader(
        data_dir=args.data_dir,
        seq_len=cfg["data"]["seq_len"],
        micro_batch_size=cfg["data"]["micro_batch_size"],
        vocab_size=cfg["model"]["vocab_size"],
        eos_token_id=cfg["data"]["eos_token_id"],
        num_workers=cfg["data"]["num_workers"],
        prefetch_factor=cfg["data"]["prefetch_factor"],
        seed=cfg["data"]["seed"],
    )
    stream = iter(AsyncCudaPrefetcher(loader, device))

    grad_accum = cfg["training"]["grad_accum_steps"]
    total_steps = cfg["training"]["total_steps"]
    os.makedirs(args.output_dir, exist_ok=True)
    model.train()

    for step in range(total_steps):
        t0 = time.perf_counter()
        lr = cosine_lr(
            step,
            total_steps,
            cfg["training"]["warmup_steps"],
            cfg["training"]["learning_rate"],
            cfg["training"]["min_learning_rate"],
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        metrics_acc = {"loss": 0.0, "ce_loss": 0.0, "balance_loss": 0.0, "mtp_loss": 0.0}

        for _ in range(grad_accum):
            batch = next(stream)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=cfg["training"]["bf16"] and device.type == "cuda",
            ):
                out = model(
                    input_ids=batch["input_ids"],
                    position_ids=batch["position_ids"],
                    return_mtp=True,
                )
                losses = criterion(
                    logits=out["logits"],
                    labels=batch["labels"],
                    router_stats=out["router_stats"],
                    mtp_logits=out["mtp_logits"],
                )
                scaled_loss = losses["loss"] / grad_accum

            scaled_loss.backward()
            for key in metrics_acc:
                metrics_acc[key] += float(losses[key].item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
        optimizer.step()

        if rank == 0 and (step + 1) % cfg["training"]["log_interval"] == 0:
            dt = time.perf_counter() - t0
            tok_per_sec = (
                cfg["data"]["micro_batch_size"]
                * cfg["data"]["seq_len"]
                * grad_accum
                * world_size
                / max(1e-6, dt)
            )
            print(
                f"step={step + 1:06d} lr={lr:.2e} loss={metrics_acc['loss']:.4f} "
                f"ce={metrics_acc['ce_loss']:.4f} moe_bal={metrics_acc['balance_loss']:.4f} "
                f"mtp={metrics_acc['mtp_loss']:.4f} tok/s={tok_per_sec:,.0f}"
            )

        if rank == 0 and (step + 1) % cfg["training"]["checkpoint_interval"] == 0:
            ckpt_path = os.path.join(args.output_dir, f"step_{step + 1:06d}.pt")
            torch.save({"step": step + 1, "model": model.state_dict()}, ckpt_path)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
