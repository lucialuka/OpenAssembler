"""Custom Multimodal Loss: Rectified Flow Velocity + Multi-Res STFT + RVQ + AV InfoNCE."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    """Spectral convergence + log-STFT magnitude loss across short/medium/long windows."""

    def __init__(
        self,
        fft_sizes: Sequence[int] = (256, 512, 1024),
        hop_sizes: Sequence[int] = (64, 128, 256),
        win_lengths: Sequence[int] = (256, 512, 1024),
    ) -> None:
        super().__init__()
        self.fft_sizes = list(fft_sizes)
        self.hop_sizes = list(hop_sizes)
        self.win_lengths = list(win_lengths)

    def forward(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        pred = pred_wav.squeeze(1).float()
        target = target_wav.squeeze(1).float()
        total = torch.zeros((), device=pred.device)

        for n_fft, hop, win_len in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            window = torch.hann_window(win_len, device=pred.device)
            p_stft = torch.stft(pred, n_fft=n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)
            t_stft = torch.stft(target, n_fft=n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)
            p_mag = torch.abs(p_stft).clamp(min=1e-6)
            t_mag = torch.abs(t_stft).clamp(min=1e-6)

            sc = torch.norm(t_mag - p_mag, p="fro") / torch.norm(t_mag, p="fro").clamp(min=1e-6)
            log_l1 = F.l1_loss(torch.log(p_mag), torch.log(t_mag))
            total = total + sc + log_l1

        return total / float(len(self.fft_sizes))


class AudioVisualFlowCodecLoss(nn.Module):
    def __init__(
        self,
        flow_video_weight: float = 1.0,
        flow_audio_weight: float = 1.0,
        stft_weight: float = 0.5,
        rvq_commit_weight: float = 0.25,
        av_sync_nce_weight: float = 0.2,
        nce_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.flow_video_weight = flow_video_weight
        self.flow_audio_weight = flow_audio_weight
        self.stft_weight = stft_weight
        self.rvq_commit_weight = rvq_commit_weight
        self.av_sync_nce_weight = av_sync_nce_weight
        self.nce_temperature = nce_temperature
        self.stft_loss = MultiResolutionSTFTLoss()

    def _av_sync_infonce(self, vid_pooled: torch.Tensor, aud_pooled: torch.Tensor) -> torch.Tensor:
        v = F.normalize(vid_pooled.float(), dim=-1)
        a = F.normalize(aud_pooled.float(), dim=-1)
        logits = (v @ a.T) / self.nce_temperature
        labels = torch.arange(v.size(0), device=v.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def forward(
        self,
        pred_v_vel: torch.Tensor,
        target_v_vel: torch.Tensor,
        pred_a_vel: torch.Tensor,
        target_a_vel: torch.Tensor,
        recon_audio: torch.Tensor,
        target_audio: torch.Tensor,
        rvq_commit: torch.Tensor,
        vid_sync_emb: torch.Tensor,
        aud_sync_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        flow_v = F.mse_loss(pred_v_vel.float(), target_v_vel.float())
        flow_a = F.mse_loss(pred_a_vel.float(), target_a_vel.float())
        stft = self.stft_loss(recon_audio, target_audio)
        sync_nce = self._av_sync_infonce(vid_sync_emb, aud_sync_emb)

        total = (
            self.flow_video_weight * flow_v
            + self.flow_audio_weight * flow_a
            + self.stft_weight * stft
            + self.rvq_commit_weight * rvq_commit
            + self.av_sync_nce_weight * sync_nce
        )
        return {
            "loss": total,
            "flow_v": flow_v.detach(),
            "flow_a": flow_a.detach(),
            "stft": stft.detach(),
            "sync_nce": sync_nce.detach(),
        }
