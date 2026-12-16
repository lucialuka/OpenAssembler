"""Heterogeneous Multi-Scale 3D Fourier Neural Operator + Unstructured MeshGraphNet."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.spectral_conv_op import SpectralConv3d


class MeshMessagePassingLayer(nn.Module):
    """Edge-conditioned graph message passing over immersed unstructured surface mesh."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_feat: torch.Tensor,
        mesh_pos: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        # node_feat: [B, M, H], mesh_pos: [B, M, 3], edge_index: [B, 2, E]
        bsz, num_nodes, h_dim = node_feat.shape
        out_nodes = []
        for b in range(bsz):
            src, dst = edge_index[b, 0], edge_index[b, 1]
            rel_pos = mesh_pos[b, dst] - mesh_pos[b, src]
            rel_dist = torch.norm(rel_pos, dim=-1, keepdim=True)
            edge_in = torch.cat([node_feat[b, src], node_feat[b, dst], rel_pos, rel_dist], dim=-1)
            msg = self.edge_mlp(edge_in)

            agg = torch.zeros((num_nodes, h_dim), device=node_feat.device, dtype=node_feat.dtype)
            agg.index_add_(0, dst, msg)
            updated = self.norm(node_feat[b] + self.node_mlp(torch.cat([node_feat[b], agg], dim=-1)))
            out_nodes.append(updated)
        return torch.stack(out_nodes, dim=0)


class FiLMFNOBlock3D(nn.Module):
    """3D SpectralConv + 1x1x1 local skip modulated by Reynolds number FiLM conditioning."""

    def __init__(self, width: int, modes: tuple[int, int, int], cond_dim: int) -> None:
        super().__init__()
        self.spectral = SpectralConv3d(width, width, modes[0], modes[1], modes[2])
        self.pointwise = nn.Conv3d(width, width, kernel_size=1)
        self.film = nn.Linear(cond_dim, width * 2)
        self.norm = nn.GroupNorm(8, width)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = gamma.view(x.size(0), -1, 1, 1, 1)
        beta = beta.view(x.size(0), -1, 1, 1, 1)
        h = self.spectral(x) + self.pointwise(x)
        h = self.norm(h) * (1.0 + gamma) + beta
        return x + F.gelu(h)


class HybridFNOMeshNet3D(nn.Module):
    """Couples Eulerian 3D FNO spectral dynamics with Lagrangian/surface MeshGraphNet corrections."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        m_cfg = cfg["model"]
        c_fields = cfg["pde"]["field_channels"]
        width = m_cfg["fno_width"]
        modes = tuple(m_cfg["fno_modes"])
        mesh_dim = m_cfg["mesh_hidden_dim"]
        cond_dim = m_cfg["cond_dim"]

        self.reynolds_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.grid_lift = nn.Conv3d(c_fields + 3, width, kernel_size=1)
        self.fno_blocks = nn.ModuleList(
            [FiLMFNOBlock3D(width, modes, cond_dim) for _ in range(m_cfg["n_fno_layers"])]
        )

        # Grid -> Mesh & Mesh -> Grid cross-representation bridge
        self.grid_to_mesh = nn.Linear(width + 3, mesh_dim)
        self.mesh_layers = nn.ModuleList(
            [MeshMessagePassingLayer(mesh_dim) for _ in range(m_cfg["n_mesh_mp_steps"])]
        )
        self.mesh_to_grid_gate = nn.Linear(mesh_dim, width)

        self.head = nn.Sequential(
            nn.Conv3d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(width, c_fields, kernel_size=1),
        )

    def _sample_grid_at_mesh(self, grid_feat: torch.Tensor, mesh_pos: torch.Tensor) -> torch.Tensor:
        """Trilinear interpolation from 3D Eulerian feature volume onto surface mesh nodes."""
        # grid_sample expects coords in [-1, 1] shaped [B, D_out, H_out, W_out, 3]
        coords = (mesh_pos * 2.0 - 1.0).unsqueeze(2).unsqueeze(3)  # [B, M, 1, 1, 3]
        sampled = F.grid_sample(grid_feat, coords, mode="bilinear", align_corners=True)
        return sampled.squeeze(-1).squeeze(-1).transpose(1, 2)  # [B, M, C]

    def _scatter_mesh_to_grid(
        self,
        mesh_feat: torch.Tensor,
        mesh_pos: torch.Tensor,
        grid_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        bsz, num_nodes, channels = mesh_feat.shape
        nx, ny, nz = grid_shape
        out = torch.zeros((bsz, channels, nx * ny * nz), device=mesh_feat.device, dtype=mesh_feat.dtype)

        ix = (mesh_pos[..., 0] * (nx - 1)).long().clamp(0, nx - 1)
        iy = (mesh_pos[..., 1] * (ny - 1)).long().clamp(0, ny - 1)
        iz = (mesh_pos[..., 2] * (nz - 1)).long().clamp(0, nz - 1)
        flat_idx = (ix * ny + iy) * nz + iz  # [B, M]

        for b in range(bsz):
            out[b].index_add_(1, flat_idx[b], mesh_feat[b].transpose(0, 1))
        return out.view(bsz, channels, nx, ny, nz)

    def step_once(
        self,
        field: torch.Tensor,
        reynolds: torch.Tensor,
        mesh_pos: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _, nx, ny, nz = field.shape
        device = field.device

        # Append normalized 3D spatial coordinates to Eulerian input channels
        gx = torch.linspace(0.0, 1.0, nx, device=device)
        gy = torch.linspace(0.0, 1.0, ny, device=device)
        gz = torch.linspace(0.0, 1.0, nz, device=device)
        coords = torch.stack(torch.meshgrid(gx, gy, gz, indexing="ij"), dim=0).unsqueeze(0).expand(bsz, -1, -1, -1, -1)

        cond = self.reynolds_mlp(torch.log10(reynolds.clamp(min=1.0)))
        h = self.grid_lift(torch.cat([field, coords], dim=1))

        # First half of FNO spectral blocks (global dynamics)
        mid = len(self.fno_blocks) // 2
        for blk in self.fno_blocks[:mid]:
            h = blk(h, cond)

        # Couple Eulerian volume -> Surface MeshGraphNet -> Eulerian boundary correction
        sampled = self._sample_grid_at_mesh(h, mesh_pos)
        m_feat = self.grid_to_mesh(torch.cat([sampled, mesh_pos], dim=-1))
        for mp in self.mesh_layers:
            m_feat = mp(m_feat, mesh_pos, edge_index)
        boundary_delta = self._scatter_mesh_to_grid(self.mesh_to_grid_gate(m_feat), mesh_pos, (nx, ny, nz))
        h = h + 0.1 * boundary_delta

        # Second half of FNO spectral blocks
        for blk in self.fno_blocks[mid:]:
            h = blk(h, cond)

        # Residual Euler time-step update: u(t + dt) = u(t) + delta_u
        return field + self.head(h)

    def forward(
        self,
        init_field: torch.Tensor,
        reynolds: torch.Tensor,
        mesh_pos: torch.Tensor,
        edge_index: torch.Tensor,
        rollout_steps: int = 1,
    ) -> torch.Tensor:
        preds = []
        cur = init_field
        for _ in range(rollout_steps):
            cur = self.step_once(cur, reynolds, mesh_pos, edge_index)
            preds.append(cur)
        return torch.stack(preds, dim=1)  # [B, K, C, Nx, Ny, Nz]
