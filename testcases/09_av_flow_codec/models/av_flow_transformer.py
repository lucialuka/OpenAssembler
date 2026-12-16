"""Dual-Stream Multimodal DiT (MMDiT) + Causal 3D Video Patchifier + RVQ Audio Neural Codec."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.rvq_op import ResidualVectorQuantizer


class AudioRVQCodec(nn.Module):
    """Strided 1D convolutional neural codec with 4-stage Residual Vector Quantization."""

    def __init__(self, dim: int = 256, rvq_stages: int = 4, codebook_size: int = 1024) -> None:
        super().__init__()
        # Downsample factor: 4 * 4 * 5 * 4 = 320 (matches 24kHz -> 75Hz acoustic frame rate)
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=9, stride=5, padding=4),
            nn.GELU(),
            nn.Conv1d(256, dim, kernel_size=7, stride=4, padding=3),
        )
        self.rvq = ResidualVectorQuantizer(
            num_stages=rvq_stages,
            codebook_size=codebook_size,
            dim=dim,
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(dim, 256, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.ConvTranspose1d(256, 128, kernel_size=9, stride=5, padding=2),
            nn.GELU(),
            nn.ConvTranspose1d(128, 64, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.ConvTranspose1d(64, 1, kernel_size=8, stride=4, padding=2),
            nn.Tanh(),
        )

    def encode(self, wav: torch.Tensor) -> Dict[str, object]:
        z = self.encoder(wav).transpose(1, 2)  # [B, T_a, D]
        rvq_out = self.rvq(z)
        rvq_out["continuous"] = z
        return rvq_out

    def decode(self, latents: torch.Tensor, target_len: int) -> torch.Tensor:
        wav = self.decoder(latents.transpose(1, 2))
        if wav.size(-1) > target_len:
            return wav[..., :target_len]
        if wav.size(-1) < target_len:
            return F.pad(wav, (0, target_len - wav.size(-1)))
        return wav


class DualStreamMMDiTBlock(nn.Module):
    """Modality-specific linear projections + adaLN-Zero + joint cross-modal attention."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        # Adaptive modulation: shift/scale/gate for attn + mlp per modality
        self.ada_v = nn.Linear(dim, dim * 6)
        self.ada_a = nn.Linear(dim, dim * 6)
        nn.init.zeros_(self.ada_v.weight)
        nn.init.zeros_(self.ada_a.weight)

        self.norm_v1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_a1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv_v = nn.Linear(dim, dim * 3)
        self.qkv_a = nn.Linear(dim, dim * 3)
        self.proj_v = nn.Linear(dim, dim)
        self.proj_a = nn.Linear(dim, dim)

        hidden = int(dim * mlp_ratio)
        self.norm_v2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_a2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp_v = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.mlp_a = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self, xv: torch.Tensor, xa: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, nv, dim = xv.shape
        na = xa.size(1)

        sh_v1, sc_v1, g_v1, sh_v2, sc_v2, g_v2 = self.ada_v(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        sh_a1, sc_a1, g_a1, sh_a2, sc_a2, g_a2 = self.ada_a(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)

        hv = self.norm_v1(xv) * (1.0 + sc_v1) + sh_v1
        ha = self.norm_a1(xa) * (1.0 + sc_a1) + sh_a1

        qv, kv, vv = self.qkv_v(hv).view(bsz, nv, 3, self.n_heads, self.head_dim).unbind(2)
        qa, ka, va = self.qkv_a(ha).view(bsz, na, 3, self.n_heads, self.head_dim).unbind(2)

        q = torch.cat([qv, qa], dim=1).transpose(1, 2)
        k = torch.cat([kv, ka], dim=1).transpose(1, 2)
        v = torch.cat([vv, va], dim=1).transpose(1, 2)

        joint = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, nv + na, dim)
        jv, ja = joint[:, :nv], joint[:, nv:]

        xv = xv + g_v1 * self.proj_v(jv)
        xa = xa + g_a1 * self.proj_a(ja)

        xv = xv + g_v2 * self.mlp_v(self.norm_v2(xv) * (1.0 + sc_v2) + sh_v2)
        xa = xa + g_a2 * self.mlp_a(self.norm_a2(xa) * (1.0 + sc_a2) + sh_a2)
        return xv, xa


class JointAudioVisualFlowModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        m_cfg = cfg["model"]
        a_cfg = cfg["audio"]
        v_cfg = cfg["video"]
        dim = m_cfg["hidden_dim"]

        self.audio_codec = AudioRVQCodec(
            dim=a_cfg["codebook_dim"],
            rvq_stages=a_cfg["rvq_stages"],
            codebook_size=a_cfg["codebook_size"],
        )
        pt, ph, pw = v_cfg["patch_size"]
        self.video_patch_dim = 3 * pt * ph * pw
        self.patch_size = (pt, ph, pw)

        self.video_in = nn.Linear(self.video_patch_dim, dim)
        self.audio_in = nn.Linear(a_cfg["codebook_dim"], dim)
        self.cond_embed = nn.Embedding(257, dim)  # 256 classes + 1 null CFG class
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.blocks = nn.ModuleList(
            [DualStreamMMDiTBlock(dim, m_cfg["n_heads"], m_cfg["mlp_ratio"]) for _ in range(m_cfg["n_layers"])]
        )
        self.video_out = nn.Linear(dim, self.video_patch_dim)
        self.audio_out = nn.Linear(dim, a_cfg["codebook_dim"])

        # Contrastive synchronization projection heads
        self.vid_sync_proj = nn.Linear(dim, 256)
        self.aud_sync_proj = nn.Linear(dim, 256)

    def patchify_video(self, video: torch.Tensor) -> torch.Tensor:
        # video: [B, 3, T, H, W] -> [B, N_patches, 3*pt*ph*pw]
        bsz, c, t, h, w = video.shape
        pt, ph, pw = self.patch_size
        x = video.view(bsz, c, t // pt, pt, h // ph, ph, w // pw, pw)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
        return x.view(bsz, -1, self.video_patch_dim)

    def unpatchify_video(self, patches: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        bsz = patches.size(0)
        pt, ph, pw = self.patch_size
        x = patches.view(bsz, t // pt, h // ph, w // pw, 3, pt, ph, pw)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(bsz, 3, t, h, w)

    def _timestep_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward_flow(
        self,
        noisy_video_patches: torch.Tensor,
        noisy_audio_latents: torch.Tensor,
        timesteps: torch.Tensor,
        cond_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        dim = self.video_in.out_features
        cond = self.time_mlp(self._timestep_embedding(timesteps, dim)) + self.cond_embed(cond_ids)

        xv = self.video_in(noisy_video_patches)
        xa = self.audio_in(noisy_audio_latents)
        for blk in self.blocks:
            xv, xa = blk(xv, xa, cond)

        return {
            "pred_v_vel": self.video_out(xv),
            "pred_a_vel": self.audio_out(xa),
            "vid_sync_emb": self.vid_sync_proj(xv.mean(dim=1)),
            "aud_sync_emb": self.aud_sync_proj(xa.mean(dim=1)),
        }
