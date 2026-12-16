"""Distributed DDP training pipeline with decoupled Flow Transformer & RVQ Codec optimizers."""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from data.distributed_av_loader import build_av_dataloader
from losses.av_multimodal_loss import AudioVisualFlowCodecLoss
from models.av_flow_transformer import JointAudioVisualFlowModel


def sample_logit_normal_t(batch_size: int, device: torch.device) -> torch.Tensor:
    """SD3-style logit-normal timestep sampling emphasizing mid-trajectory flow transitions."""
    u = torch.randn(batch_size, device=device)
    return torch.sigmoid(u).clamp(1e-3, 1.0 - 1e-3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Joint Audio-Visual Flow + RVQ Codec")
    parser.add_argument("--config", type=str, default="configs/av_flow_large.yaml")
    parser.add_argument("--shard-dir", type=str, default="./av_shards")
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

    model = JointAudioVisualFlowModel(cfg).to(device)
    raw_model = model
    if distributed:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    codec_params = list(raw_model.audio_codec.parameters())
    codec_ids = {id(p) for p in codec_params}
    flow_params = [p for p in raw_model.parameters() if id(p) not in codec_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": flow_params, "lr": cfg["training"]["flow_lr"]},
            {"params": codec_params, "lr": cfg["training"]["codec_lr"]},
        ],
        weight_decay=cfg["training"]["weight_decay"],
    )
    criterion = AudioVisualFlowCodecLoss(**cfg["loss"])
    loader = build_av_dataloader(cfg, args.shard_dir)
    stream = iter(loader)
    os.makedirs(args.output_dir, exist_ok=True)

    model.train()
    for step in range(1, cfg["training"]["total_steps"] + 1):
        t0 = time.perf_counter()
        batch = next(stream)
        video = batch["video"].to(device, non_blocking=True)
        audio = batch["audio"].to(device, non_blocking=True)
        cond_ids = batch["cond_id"].to(device, non_blocking=True)

        # Classifier-Free Guidance conditioning dropout (256 = null token)
        drop_mask = torch.rand_like(cond_ids.float()) < cfg["model"]["cfg_dropout_prob"]
        cond_ids = torch.where(drop_mask, torch.full_like(cond_ids, 256), cond_ids)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=cfg["training"]["bf16"] and device.type == "cuda",
        ):
            # Stage 1: Audio RVQ Codec encode & waveform reconstruction
            codec_out = raw_model.audio_codec.encode(audio)
            a_clean = codec_out["quantized"]
            recon_audio = raw_model.audio_codec.decode(a_clean, target_len=audio.size(-1))

            # Stage 2: Rectified Flow linear interpolation x_t = (1 - t) * noise + t * data
            v_clean = raw_model.patchify_video(video)
            bsz = video.size(0)
            t = sample_logit_normal_t(bsz, device)
            t_view = t.view(bsz, 1, 1)

            v_noise = torch.randn_like(v_clean)
            a_noise = torch.randn_like(a_clean)
            v_t = (1.0 - t_view) * v_noise + t_view * v_clean
            a_t = (1.0 - t_view) * a_noise + t_view * a_clean.detach()

            flow_out = raw_model.forward_flow(v_t, a_t, t, cond_ids)
            losses = criterion(
                pred_v_vel=flow_out["pred_v_vel"],
                target_v_vel=v_clean - v_noise,
                pred_a_vel=flow_out["pred_a_vel"],
                target_a_vel=a_clean.detach() - a_noise,
                recon_audio=recon_audio,
                target_audio=audio,
                rvq_commit=codec_out["commit_loss"],
                vid_sync_emb=flow_out["vid_sync_emb"],
                aud_sync_emb=flow_out["aud_sync_emb"],
            )

        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
        optimizer.step()

        if rank == 0 and step % cfg["training"]["log_interval"] == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"step={step:06d} loss={losses['loss'].item():.4f} "
                f"flow_v={losses['flow_v'].item():.4f} flow_a={losses['flow_a'].item():.4f} "
                f"stft={losses['stft'].item():.4f} sync={losses['sync_nce'].item():.4f} {ms:.1f}ms"
            )
        if rank == 0 and step % cfg["training"]["checkpoint_interval"] == 0:
            torch.save(
                {"step": step, "model": raw_model.state_dict()},
                os.path.join(args.output_dir, f"step_{step:06d}.pt"),
            )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
