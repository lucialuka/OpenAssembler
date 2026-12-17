from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.sde_milstein_triton import fused_milstein_step, lob_hawkes_scan


class RoughVolatilityNeuralSDE(nn.Module):
    """
    Fractional/rough volatility latent Neural SDE using Volterra power-law kernel
    weights (t - s)^{H - 0.5} combined with Milstein stochastic stepping.
    """

    def __init__(self, latent_dim: int, rollout_steps: int, hurst_init: float = 0.14) -> None:
        super().__init__()
        self.rollout_steps = rollout_steps
        self.logit_hurst = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(hurst_init)))))
        self.drift_net = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
        self.diff_net = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.Softplus())
        self.price_head = nn.Linear(latent_dim, 2)  # [pred_return, pred_volatility]

    def forward(self, z0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, d = z0.shape
        device = z0.device
        dt = 1.0 / self.rollout_steps
        h_param = torch.sigmoid(self.logit_hurst) * 0.45 + 0.05  # Rough regime H in (0.05, 0.50)

        z = z0
        states = []
        # Pre-generate correlated fractional increments via truncated Riemann-Liouville weights
        base_dw = torch.randn((b, self.rollout_steps, d), device=device, dtype=z0.dtype) * (dt ** 0.5)
        for step in range(self.rollout_steps):
            lags = torch.arange(step + 1, 0, -1, device=device, dtype=z0.dtype) * dt
            volterra_w = lags.pow(h_param - 0.5)
            volterra_w = volterra_w / volterra_w.norm().clamp(min=1e-5)
            rough_dw = torch.einsum("s,bsd->bd", volterra_w, base_dw[:, : step + 1])

            mu = self.drift_net(z)
            sig = self.diff_net(z) * 0.25
            dsig = torch.sigmoid(z) * 0.25
            z = fused_milstein_step(z, mu, sig, dsig, rough_dw, dt)
            states.append(z)

        traj = torch.stack(states, dim=1)  # [B, H, D]
        out = self.price_head(traj)
        return traj, out[:, :, 0], F.softplus(out[:, :, 1])


class HierarchicalLOBStochasticController(nn.Module):
    """
    Heterogeneous optimal execution & microstructure forecasting model:
      1. Multi-Scale Dilated Causal Conv + Custom CUDA Irregular-Time Hawkes Order-Flow Scan
      2. Cross-Level Limit Order Book Queue Attention
      3. Rough-Volatility Neural SDE Liquidity Rollout
      4. Hamilton-Jacobi-Bellman (HJB) Execution Policy + Value Critic
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        dcfg, mcfg = cfg["data"], cfg["model"]
        d_model = mcfg["d_model"]

        self.level_proj = nn.Linear(4, d_model)
        self.level_attn = nn.MultiheadAttention(d_model, mcfg["num_heads"], dropout=mcfg["dropout"], batch_first=True)
        self.event_emb = nn.Embedding(dcfg["num_event_types"], d_model)
        self.flow_proj = nn.Linear(1, d_model)

        self.hawkes_log_beta = nn.Parameter(torch.linspace(-1.5, 1.5, d_model))
        self.dilated_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, dilation=4, padding=4),
            nn.GELU(),
        )
        self.to_sde = nn.Linear(d_model, mcfg["sde_latent_dim"])
        self.rough_sde = RoughVolatilityNeuralSDE(mcfg["sde_latent_dim"], mcfg["sde_rollout_steps"], mcfg["hurst_init"])

        # HJB optimal execution policy outputs child slice fractions & limit/market urgency per step
        self.hjb_policy = nn.Sequential(
            nn.Linear(mcfg["sde_latent_dim"] + 2, 128),
            nn.SiLU(),
            nn.Linear(128, 2),  # [slice_logit, market_order_ratio]
        )
        self.value_critic = nn.Sequential(
            nn.Linear(mcfg["sde_latent_dim"] + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        b, t_len, levels, _ = batch.lob_state.shape
        # Cross-level queue attention at latest snapshot + compressed summary across sequence
        last_lob = self.level_proj(batch.lob_state[:, -1])  # [B, L, D]
        q_attn, _ = self.level_attn(last_lob, last_lob, last_lob, need_weights=False)
        book_ctx = q_attn.mean(dim=1, keepdim=True)  # [B, 1, D]

        # Sequence L3 tick stream fed through custom CUDA Hawkes exponential-decay scan
        l3_in = self.event_emb(batch.event_types) + self.flow_proj(batch.signed_vol.unsqueeze(-1)) + book_ctx
        beta = F.softplus(self.hawkes_log_beta) + 1e-3
        hawkes_seq = lob_hawkes_scan(l3_in, batch.event_dt_ms, beta)  # [B, T, D]

        conv_out = self.dilated_conv(hawkes_seq.transpose(1, 2))[:, :, :t_len].transpose(1, 2)
        z0 = self.to_sde(conv_out[:, -1])

        sde_traj, pred_ret, pred_vol = self.rough_sde(z0)
        h_steps = sde_traj.shape[1]

        # Autoregressive HJB control rollout enforcing inventory liquidation constraint
        rem_inv = batch.init_inventory.clone()
        slices = []
        mkt_ratios = []
        for s in range(h_steps):
            time_left = torch.full((b, 1), (h_steps - s) / h_steps, device=z0.device, dtype=z0.dtype)
            pol_in = torch.cat([sde_traj[:, s], rem_inv.unsqueeze(-1), time_left], dim=-1)
            raw = self.hjb_policy(pol_in)
            frac = torch.sigmoid(raw[:, 0]) if s < h_steps - 1 else torch.ones_like(rem_inv)
            trade_qty = rem_inv * frac
            rem_inv = (rem_inv - trade_qty).clamp(min=0.0)
            slices.append(trade_qty)
            mkt_ratios.append(torch.sigmoid(raw[:, 1]))

        slice_schedule = torch.stack(slices, dim=1)       # [B, H]
        market_mix = torch.stack(mkt_ratios, dim=1)       # [B, H]
        value_est = self.value_critic(torch.cat([z0, batch.init_inventory.unsqueeze(-1)], dim=-1)).squeeze(-1)

        return {
            "slice_schedule": slice_schedule,
            "market_mix": market_mix,
            "pred_ret": pred_ret,
            "pred_vol": pred_vol,
            "value_est": value_est,
        }
