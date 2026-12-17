from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.eda_ops import compute_density_grid


class BipartiteHypergraphLayer(nn.Module):
    """Cell -> Hypernet -> Cell attention message passing over variable-degree CSR nets."""

    def __init__(self, node_dim: int, net_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.cell_to_net = nn.Linear(node_dim, net_dim)
        self.net_gate = nn.Linear(net_dim + 1, net_dim)
        self.net_to_cell = nn.Linear(net_dim, node_dim)
        self.norm = nn.LayerNorm(node_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_cell: torch.Tensor,
        net_ptr: torch.Tensor,
        net_pins: torch.Tensor,
        net_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_nets = net_weights.shape[0]
        counts = (net_ptr[1:] - net_ptr[:-1]).long()
        edge_ids = torch.repeat_interleave(torch.arange(num_nets, device=h_cell.device), counts)
        pin_ids = net_pins.long()

        # Cell -> Net mean pooling
        msg_c2n = self.cell_to_net(h_cell[pin_ids])
        net_sum = torch.zeros((num_nets, msg_c2n.shape[-1]), device=h_cell.device, dtype=h_cell.dtype)
        net_sum.index_add_(0, edge_ids, msg_c2n)
        net_feat = net_sum / counts.clamp(min=1).unsqueeze(-1).to(h_cell.dtype)
        net_feat = F.gelu(self.net_gate(torch.cat([net_feat, torch.log1p(net_weights).unsqueeze(-1)], dim=-1)))

        # Net -> Cell scatter
        msg_n2c = self.net_to_cell(net_feat[edge_ids])
        cell_sum = torch.zeros_like(h_cell)
        cell_sum.index_add_(0, pin_ids, msg_n2c)
        deg = torch.bincount(pin_ids, minlength=h_cell.shape[0]).clamp(min=1).unsqueeze(-1).to(h_cell.dtype)
        return self.norm(h_cell + self.dropout(cell_sum / deg))


class SpectralFourierUNet2D(nn.Module):
    """2D Fourier-augmented U-Net predicting die congestion map and electrostatic potential field."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, channels, 3, padding=1), nn.GroupNorm(8, channels), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1), nn.GroupNorm(8, channels * 2), nn.GELU())
        self.fft_weight = nn.Parameter(torch.randn(channels * 2, channels * 2, 8, 8, dtype=torch.cfloat) * 0.02)
        self.up = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.out_head = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 3, 1),  # [rudy_congestion, force_x, force_y]
        )

    def forward(self, density_grid: torch.Tensor) -> torch.Tensor:
        # density_grid: [B, 1, G, G]
        e1 = self.enc1(density_grid)
        e2 = self.enc2(e1)

        # Low-frequency 2D FFT spectral mixing (models global electrostatic Poisson solver)
        e2_ft = torch.fft.rfft2(e2.float())
        k = min(8, e2_ft.shape[-2], e2_ft.shape[-1])
        mixed_low = torch.einsum("bixy,ioxy->boxy", e2_ft[:, :, :k, :k], self.fft_weight[:, :, :k, :k])
        e2_ft = e2_ft.clone()
        e2_ft[:, :, :k, :k] = mixed_low
        e2_spec = torch.fft.irfft2(e2_ft, s=e2.shape[-2:]).to(e2.dtype)

        u1 = self.up(e2 + e2_spec)
        return self.out_head(torch.cat([e1, u1], dim=1))


class HypergraphDiffusionCircuitPlacer(nn.Module):
    """
    Heterogeneous ASIC/VLSI Macro Placer & Global Router:
      1. Bipartite Pin-Cell-Net Hypergraph Encoder
      2. 2D Spectral Fourier U-Net (electrostatic & routing congestion field)
      3. Conditional Diffusion Score Network refining cell (x, y) coordinates
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        mcfg = cfg["model"]
        self.grid_size = cfg["data"]["grid_size"]
        self.node_emb = nn.Linear(6 + 2 + 1, mcfg["node_dim"])  # cell_feats + noisy_xy + diffusion_t
        self.hg_layers = nn.ModuleList(
            [BipartiteHypergraphLayer(mcfg["node_dim"], mcfg["net_dim"], mcfg["dropout"]) for _ in range(mcfg["hypergraph_layers"])]
        )
        self.fourier_unet = SpectralFourierUNet2D(mcfg["unet_channels"])
        self.score_head = nn.Sequential(
            nn.Linear(mcfg["node_dim"] + 3, mcfg["node_dim"]),
            nn.SiLU(),
            nn.Linear(mcfg["node_dim"], 2),
        )

    def forward(self, batch, noisy_xy: torch.Tensor, t_step: torch.Tensor) -> Dict[str, torch.Tensor]:
        t_per_cell = t_step[batch.cell_batch_idx].unsqueeze(-1)
        h = self.node_emb(torch.cat([batch.cell_feats, noisy_xy, t_per_cell], dim=-1))
        for layer in self.hg_layers:
            h = layer(h, batch.net_ptr, batch.net_pins, batch.net_weights)

        density = compute_density_grid(
            noisy_xy.clamp(0.01, 0.99), batch.cell_sizes, batch.cell_batch_idx, batch.num_graphs, self.grid_size
        )
        field = self.fourier_unet(density.unsqueeze(1))  # [B, 3, G, G]

        # Sample local congestion & electrostatic force at each cell's coordinate
        sampled_fields = []
        for g in range(batch.num_graphs):
            mask = batch.cell_batch_idx == g
            xy_g = noisy_xy[mask].clamp(0.0, 1.0) * 2.0 - 1.0  # [-1, 1] for grid_sample
            grid = xy_g.view(1, -1, 1, 2)
            samp = F.grid_sample(field[g : g + 1], grid, align_corners=True).squeeze(0).squeeze(-1).transpose(0, 1)
            sampled_fields.append(samp)
        local_field = torch.cat(sampled_fields, dim=0)  # [N_total, 3]

        pred_eps = self.score_head(torch.cat([h, local_field], dim=-1))
        pred_xy = (noisy_xy - 0.25 * pred_eps).clamp(0.02, 0.98)
        return {
            "pred_eps": pred_eps,
            "pred_xy": pred_xy,
            "density_grid": density,
            "rudy_map": F.softplus(field[:, 0]),
            "electro_force": field[:, 1:],
        }
