"""Midpoint ODE solver with Classifier-Free Guidance (CFG) for joint A/V synthesis."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import yaml

from models.av_flow_transformer import JointAudioVisualFlowModel


@torch.inference_mode()
def generate_av_clip(
    model: JointAudioVisualFlowModel,
    cfg: dict,
    cond_id: int,
    num_steps: int = 32,
    cfg_scale: float = 3.5,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    v_cfg = cfg["video"]
    a_cfg = cfg["audio"]
    pt, ph, pw = v_cfg["patch_size"]
    n_v_patches = (v_cfg["num_frames"] // pt) * (v_cfg["height"] // ph) * (v_cfg["width"] // pw)
    audio_samples = int(a_cfg["sample_rate"] * a_cfg["clip_seconds"])
    n_a_frames = audio_samples // a_cfg["hop_length"]

    v_state = torch.randn((1, n_v_patches, model.video_patch_dim), device=device)
    a_state = torch.randn((1, n_a_frames, a_cfg["codebook_dim"]), device=device)

    cond_pair = torch.tensor([cond_id, 256], dtype=torch.long, device=device)  # [cond, null]
    dt = 1.0 / float(num_steps)

    def _guided_velocity(v_cur: torch.Tensor, a_cur: torch.Tensor, t_val: float):
        t_vec = torch.full((2,), t_val, device=device)
        out = model.forward_flow(
            torch.cat([v_cur, v_cur], dim=0),
            torch.cat([a_cur, a_cur], dim=0),
            t_vec,
            cond_pair,
        )
        vv_cond, vv_uncond = out["pred_v_vel"].chunk(2, dim=0)
        va_cond, va_uncond = out["pred_a_vel"].chunk(2, dim=0)
        return (
            vv_uncond + cfg_scale * (vv_cond - vv_uncond),
            va_uncond + cfg_scale * (va_cond - va_uncond),
        )

    # 2nd-order Midpoint ODE integration from t=0 (noise) -> t=1 (joint audio-video data)
    for step in range(num_steps):
        t0 = step * dt
        kv1, ka1 = _guided_velocity(v_state, a_state, t0)
        v_mid = v_state + 0.5 * dt * kv1
        a_mid = a_state + 0.5 * dt * ka1
        kv2, ka2 = _guided_velocity(v_mid, a_mid, t0 + 0.5 * dt)
        v_state = v_state + dt * kv2
        a_state = a_state + dt * ka2

    video = model.unpatchify_video(v_state, v_cfg["num_frames"], v_cfg["height"], v_cfg["width"])
    waveform = model.audio_codec.decode(a_state, target_len=audio_samples)
    return video[0], waveform[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio-Visual Rectified Flow ODE Inference")
    parser.add_argument("--config", type=str, default="configs/av_flow_large.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--cond-id", type=int, default=7)
    parser.add_argument("--num-steps", type=int, default=16)
    parser.add_argument("--cfg-scale", type=float, default=3.5)
    parser.add_argument("--out-dir", type=str, default="./generated_av")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JointAudioVisualFlowModel(cfg).to(device).eval()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model", ckpt), strict=False)

    os.makedirs(args.out_dir, exist_ok=True)
    video, audio = generate_av_clip(
        model, cfg, cond_id=args.cond_id, num_steps=args.num_steps, cfg_scale=args.cfg_scale, device=device
    )
    out_npz = os.path.join(args.out_dir, f"clip_cond{args.cond_id}.npz")
    np.savez(out_npz, video=video.cpu().numpy(), audio=audio.cpu().numpy())
    print(f"Generated {out_npz} video={tuple(video.shape)} audio={tuple(audio.shape)}")


if __name__ == "__main__":
    main()
