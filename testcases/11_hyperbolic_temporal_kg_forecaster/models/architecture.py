from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.lorentz_ext import exp_map_origin, log_map_origin, lorentz_pairwise_distance


class LorentzianRelationalGNNLayer(nn.Module):
    """Hyperbolic message passing using Lorentzian geodesic attention & Fréchet centroid aggregation."""

    def __init__(self, lorentz_dim: int, num_relations: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.space_dim = lorentz_dim - 1
        self.rel_boost = nn.Embedding(num_relations, self.space_dim)
        self.lin_tangent = nn.Linear(self.space_dim, self.space_dim)
        self.attn_temp = nn.Parameter(torch.tensor(1.0))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_src: torch.Tensor,        # [B, D] on H_K
        h_nbr: torch.Tensor,        # [B, K, D] on H_K
        nbr_rels: torch.Tensor,     # [B, K]
        nbr_dt: torch.Tensor,       # [B, K]
        nbr_mask: torch.Tensor,     # [B, K]
        curvature_abs: float,
    ) -> torch.Tensor:
        # Relational boost in tangent space before re-projecting onto hyperboloid
        nbr_tan = log_map_origin(h_nbr, curvature_abs)
        rel_shift = self.rel_boost(nbr_rels)
        time_decay = torch.exp(-torch.log1p(nbr_dt).unsqueeze(-1) * 0.25)
        shifted_nbr = exp_map_origin(self.dropout(self.lin_tangent(nbr_tan + rel_shift)) * time_decay, curvature_abs)

        # Custom CUDA kernel for pairwise Lorentzian geodesic distances
        dists = lorentz_pairwise_distance(h_src, shifted_nbr, curvature_abs)  # [B, K]
        logits = -dists * F.softplus(self.attn_temp)
        logits = logits.masked_fill(~nbr_mask, -1e4)
        weights = F.softmax(logits, dim=-1)

        # Lorentz centroid aggregation: mu = sum w_i y_i / (sqrt(c) * |<sum w_i y_i, sum w_i y_i>_L|^{1/2})
        weighted_sum = torch.einsum("bk,bkd->bd", weights, shifted_nbr)
        minkowski_sq = (-weighted_sum[:, :1] ** 2 + (weighted_sum[:, 1:] ** 2).sum(dim=-1, keepdim=True))
        norm = torch.sqrt((-minkowski_sq).clamp(min=1e-6))
        centroid = weighted_sum / (norm * (curvature_abs ** 0.5))

        # Residual fusion via origin tangent space
        fused_tan = 0.5 * (log_map_origin(h_src, curvature_abs) + log_map_origin(centroid, curvature_abs))
        return exp_map_origin(fused_tan, curvature_abs)


class ContinuousTimeHawkesBranch(nn.Module):
    """Neural Hawkes process modeling continuous-time excitation and decay of relation intensities."""

    def __init__(self, hawkes_dim: int, num_relations: int) -> None:
        super().__init__()
        self.rel_emb = nn.Embedding(num_relations, hawkes_dim)
        self.cell_proj = nn.Linear(hawkes_dim * 2, hawkes_dim * 4)
        self.intensity_head = nn.Linear(hawkes_dim, num_relations)

    def forward(
        self,
        h_state: torch.Tensor,    # [B, H]
        rel: torch.Tensor,        # [B]
        delta_t: torch.Tensor,    # [B]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_vec = self.rel_emb(rel)
        gates = self.cell_proj(torch.cat([h_state, r_vec], dim=-1))
        c_bar, c_impulse, decay_raw, out_gate = gates.chunk(4, dim=-1)
        decay = F.softplus(decay_raw) + 1e-3
        dt = torch.log1p(delta_t).unsqueeze(-1)
        c_t = c_bar + (c_impulse - c_bar) * torch.exp(-decay * dt)
        h_t = torch.sigmoid(out_gate) * torch.tanh(c_t)
        intensities = F.softplus(self.intensity_head(h_t)) + 1e-5
        return h_t, intensities, decay


class SpectralChebyshevTemporalBlock(nn.Module):
    """Spectral temporal fusion block combining Chebyshev polynomial filtering with gated self-attention."""

    def __init__(self, dim: int, num_heads: int, cheb_order: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.cheb_order = cheb_order
        self.cheb_weights = nn.Parameter(torch.randn(cheb_order + 1, dim, dim) * (1.0 / math.sqrt(dim)))
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: [B, T_tokens, D]
        attn_out, _ = self.attn(x_seq, x_seq, x_seq, need_weights=False)
        x = self.norm1(x_seq + attn_out)

        # Normalized 1D temporal Laplacian polynomial filter
        t_len = x.shape[1]
        adj = torch.eye(t_len, device=x.device, dtype=x.dtype)
        if t_len > 1:
            off = torch.ones(t_len - 1, device=x.device, dtype=x.dtype) * 0.5
            adj = adj + torch.diag(off, 1) + torch.diag(off, -1)
        lap = torch.eye(t_len, device=x.device, dtype=x.dtype) - adj / adj.sum(dim=-1, keepdim=True)

        t0 = x
        out = torch.einsum("btd,df->btf", t0, self.cheb_weights[0])
        if self.cheb_order >= 1:
            t1 = torch.einsum("ij,bjd->bid", lap, t0)
            out = out + torch.einsum("btd,df->btf", t1, self.cheb_weights[1])
            for k in range(2, self.cheb_order + 1):
                tk = 2.0 * torch.einsum("ij,bjd->bid", lap, t1) - t0
                out = out + torch.einsum("btd,df->btf", tk, self.cheb_weights[k])
                t0, t1 = t1, tk

        return self.norm2(x + self.ffn(out))


class DualCurvatureTemporalKGForecaster(nn.Module):
    """
    Heterogeneous dual-manifold temporal knowledge graph forecaster:
      - Branch A: Lorentzian Hyperbolic GNN with custom CUDA geodesic kernel
      - Branch B: Continuous-Time Neural Hawkes intensity branch
      - Bridge: Cross-Manifold Tangent Fusion + Spectral Chebyshev Temporal Transformer
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        mcfg = cfg["model"]
        dcfg = cfg["data"]
        self.lorentz_dim = mcfg["lorentz_dim"]
        self.hawkes_dim = mcfg["hawkes_dim"]
        self.trans_dim = mcfg["transformer_dim"]

        self.entity_tan_emb = nn.Embedding(dcfg["num_entities"], self.lorentz_dim - 1)
        self.entity_hawkes_emb = nn.Embedding(dcfg["num_entities"], self.hawkes_dim)
        self.rel_proj = nn.Embedding(dcfg["num_relations"], self.trans_dim)
        nn.init.normal_(self.entity_tan_emb.weight, std=0.05)

        self.log_curvature = nn.Parameter(torch.tensor(math.log(abs(mcfg["init_curvature"]))))
        self.gnn_layers = nn.ModuleList(
            [
                LorentzianRelationalGNNLayer(self.lorentz_dim, dcfg["num_relations"], mcfg["dropout"])
                for _ in range(mcfg["num_gnn_layers"])
            ]
        )
        self.hawkes = ContinuousTimeHawkesBranch(self.hawkes_dim, dcfg["num_relations"])
        self.bridge_lorentz = nn.Linear(self.lorentz_dim - 1, self.trans_dim)
        self.bridge_hawkes = nn.Linear(self.hawkes_dim, self.trans_dim)
        self.spectral_blocks = nn.ModuleList(
            [
                SpectralChebyshevTemporalBlock(
                    self.trans_dim, mcfg["num_heads"], mcfg["chebyshev_order"], mcfg["dropout"]
                )
                for _ in range(mcfg["num_temporal_layers"])
            ]
        )
        self.to_lorentz_query = nn.Linear(self.trans_dim, self.lorentz_dim - 1)
        self.time_delta_head = nn.Sequential(nn.Linear(self.trans_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    @property
    def curvature_abs(self) -> float:
        return float(torch.exp(self.log_curvature.clamp(-3.0, 2.0)).item())

    def encode_entities_hyperbolic(self, node_ids: torch.Tensor) -> torch.Tensor:
        return exp_map_origin(self.entity_tan_emb(node_ids), self.curvature_abs)

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        c_abs = self.curvature_abs
        h_src = self.encode_entities_hyperbolic(batch.src)
        h_nbr = self.encode_entities_hyperbolic(batch.nbr_nodes)

        for layer in self.gnn_layers:
            h_src = layer(h_src, h_nbr, batch.nbr_rels, batch.nbr_dt, batch.nbr_mask, c_abs)

        h_hawkes_init = self.entity_hawkes_emb(batch.src)
        h_hawkes, intensities, decay = self.hawkes(h_hawkes_init, batch.rel, batch.delta_t)

        # Cross-manifold token sequence: [Hyperbolic Tangent Token, Hawkes State Token, Relation Query Token]
        tok_hyp = self.bridge_lorentz(log_map_origin(h_src, c_abs))
        tok_hwk = self.bridge_hawkes(h_hawkes)
        tok_rel = self.rel_proj(batch.rel)
        seq = torch.stack([tok_hyp, tok_hwk, tok_rel], dim=1)

        for block in self.spectral_blocks:
            seq = block(seq)

        fused = seq.mean(dim=1)
        query_hyp = exp_map_origin(self.to_lorentz_query(fused), c_abs)

        # Score positive + negative candidate entities in hyperbolic space using fused CUDA kernel
        cand_ids = torch.cat([batch.dst.unsqueeze(1), batch.neg_dst], dim=1)  # [B, 1 + N_neg]
        cand_hyp = self.encode_entities_hyperbolic(cand_ids)
        cand_dists = lorentz_pairwise_distance(query_hyp, cand_hyp, c_abs)

        pred_log_dt = self.time_delta_head(fused).squeeze(-1)
        return {
            "pos_dist": cand_dists[:, 0],
            "neg_dists": cand_dists[:, 1:],
            "intensities": intensities,
            "decay": decay,
            "pred_log_dt": pred_log_dt,
            "query_hyp": query_hyp,
            "curvature_abs": torch.exp(self.log_curvature.clamp(-3.0, 2.0)),
        }
