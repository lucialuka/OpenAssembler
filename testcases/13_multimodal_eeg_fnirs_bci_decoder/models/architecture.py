from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from kernels.triton_morlet_conv import fused_morlet_envelope, spd_logm


class GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class SPDBiMapLayer(nn.Module):
    """Riemannian Bilinear Mapping Y = W^T X W preserving Symmetric Positive Definiteness."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        w = torch.linalg.qr(torch.randn(in_dim, out_dim))[0]
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Soft orthogonalization via polar-like normalization keeps W near Stiefel manifold
        w_orth = self.weight / (torch.linalg.norm(self.weight, dim=0, keepdim=True) + 1e-6)
        return w_orth.T @ x @ w_orth


class HemodynamicNeuralODEBranch(nn.Module):
    """RK4 continuous-time Neural ODE tracking slow HbO/HbR optical brain dynamics."""

    def __init__(self, c_fnirs: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(c_fnirs * 2, hidden_dim)
        self.ode_func = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gru_update = nn.GRUCell(hidden_dim, hidden_dim)

    def _rk4_step(self, h: torch.Tensor, t: float, dt: float) -> torch.Tensor:
        def f(state, ts):
            t_col = torch.full((state.shape[0], 1), ts, device=state.device, dtype=state.dtype)
            return self.ode_func(torch.cat([state, t_col], dim=-1))

        k1 = f(h, t)
        k2 = f(h + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(h + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(h + dt * k3, t + dt)
        return h + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def forward(self, fnirs: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # fnirs: [B, 2, C, T]
        b, _, c, t_len = fnirs.shape
        seq = fnirs.reshape(b, 2 * c, t_len).transpose(1, 2)  # [B, T, 2C]
        obs = self.in_proj(seq)
        h = torch.zeros(b, obs.shape[-1], device=fnirs.device, dtype=fnirs.dtype)
        states = []
        for idx in range(t_len):
            if idx > 0:
                dt = float(times[idx] - times[idx - 1])
                h = self._rk4_step(h, float(times[idx - 1]), dt)
            h = self.gru_update(obs[:, idx], h)
            states.append(h)
        return torch.stack(states, dim=1)  # [B, T_fnirs, H]


class RiemannianEEGfNIRSBCIDecoder(nn.Module):
    """
    Three-pathway heterogeneous BCI decoder:
      - Path 1: Learnable Complex Morlet Wavelet Filterbank + Temporal ConvNet (EEG 1000Hz)
      - Path 2: Riemannian SPD BiMap + CUDA LogEig Tangent Space Projection (EEG spatial topology)
      - Path 3: Continuous-Time Hemodynamic Neural ODE (fNIRS 10Hz)
      - Fusion: Asynchronous Cross-Modal Multihead Attention + Subject-Adversarial Head
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        dcfg, mcfg = cfg["data"], cfg["model"]
        self.wavelet_freqs = nn.Parameter(torch.linspace(4.0, 38.0, mcfg["wavelet_bands"]))
        self.wavelet_sigmas = nn.Parameter(torch.full((mcfg["wavelet_bands"],), 0.25))
        self.kernel_size = mcfg["wavelet_kernel_size"]

        self.eeg_spatial_conv = nn.Sequential(
            nn.Conv2d(dcfg["eeg_channels"], 64, kernel_size=(1, 1)),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, mcfg["fusion_dim"], kernel_size=(mcfg["wavelet_bands"], 9), stride=(1, 8), padding=(0, 4)),
            nn.BatchNorm2d(mcfg["fusion_dim"]),
            nn.GELU(),
        )

        spd_h = mcfg["spd_dim_hidden"]
        self.bimap = SPDBiMapLayer(dcfg["eeg_channels"], spd_h)
        self.spd_proj = nn.Sequential(
            nn.Linear((spd_h * (spd_h + 1)) // 2, mcfg["fusion_dim"]),
            nn.LayerNorm(mcfg["fusion_dim"]),
            nn.GELU(),
        )

        self.fnirs_ode = HemodynamicNeuralODEBranch(dcfg["fnirs_channels"], mcfg["ode_hidden"])
        self.fnirs_proj = nn.Linear(mcfg["ode_hidden"], mcfg["fusion_dim"])

        self.cross_attn = nn.MultiheadAttention(mcfg["fusion_dim"], mcfg["num_heads"], dropout=mcfg["dropout"], batch_first=True)
        self.norm = nn.LayerNorm(mcfg["fusion_dim"])
        self.classifier = nn.Sequential(
            nn.Dropout(mcfg["dropout"]),
            nn.Linear(mcfg["fusion_dim"] * 2, mcfg["fusion_dim"]),
            nn.GELU(),
            nn.Linear(mcfg["fusion_dim"], dcfg["num_classes"]),
        )
        self.subject_disc = nn.Sequential(
            nn.Linear(mcfg["fusion_dim"], 128),
            nn.ReLU(),
            nn.Linear(128, dcfg["num_subjects"]),
        )

    def forward(self, batch, grl_lambda: float = 1.0) -> Dict[str, torch.Tensor]:
        # Path 1: Morlet wavelet analytic amplitude
        env = fused_morlet_envelope(batch.eeg, self.wavelet_freqs, self.wavelet_sigmas, self.kernel_size)
        eeg_tokens = self.eeg_spatial_conv(env).squeeze(2).transpose(1, 2)  # [B, T', D]

        # Path 2: Riemannian SPD BiMap -> CUDA LogEig -> upper triangular vector
        spd_mapped = self.bimap(batch.eeg_cov)
        spd_log = spd_logm(spd_mapped)
        triu_idx = torch.triu_indices(spd_log.shape[1], spd_log.shape[2], device=spd_log.device)
        spd_vec = spd_log[:, triu_idx[0], triu_idx[1]]
        spd_feat = self.spd_proj(spd_vec)  # [B, D]

        # Path 3: Hemodynamic Neural ODE
        fnirs_seq = self.fnirs_proj(self.fnirs_ode(batch.fnirs, batch.fnirs_times))  # [B, T_f, D]

        # Asynchronous cross-modal alignment: EEG queries attend to slow fNIRS trajectories
        attn_out, _ = self.cross_attn(eeg_tokens, fnirs_seq, fnirs_seq, need_weights=False)
        eeg_fused = self.norm(eeg_tokens + attn_out).mean(dim=1)
        fnirs_pooled = fnirs_seq.mean(dim=1)

        joint = torch.cat([eeg_fused + spd_feat, fnirs_pooled], dim=-1)
        logits = self.classifier(joint)
        subj_logits = self.subject_disc(GradientReversalFn.apply(eeg_fused + spd_feat, grl_lambda))

        return {
            "logits": logits,
            "subj_logits": subj_logits,
            "eeg_emb": F.normalize(eeg_fused, dim=-1),
            "fnirs_emb": F.normalize(fnirs_pooled, dim=-1),
            "spd_log": spd_log,
        }
