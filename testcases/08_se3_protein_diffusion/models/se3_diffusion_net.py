"""SE(3)-Equivariant Dual-Track Pairformer + Invariant Point Attention Diffusion Network."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.ipa_op import apply_rigid, fused_ipa_attention, invert_apply_rigid, quat_to_rot_matrix


class SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class TriangleMultiplicativeUpdate(nn.Module):
    """Enforces 3D triangle inequality geometry across the N x N pair tensor."""

    def __init__(self, pair_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(pair_dim)
        self.proj_a = nn.Linear(pair_dim, hidden_dim)
        self.gate_a = nn.Linear(pair_dim, hidden_dim)
        self.proj_b = nn.Linear(pair_dim, hidden_dim)
        self.gate_b = nn.Linear(pair_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, pair_dim)
        self.out_gate = nn.Linear(pair_dim, pair_dim)

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        z = self.norm(pair)
        m = pair_mask.unsqueeze(-1)
        a = self.proj_a(z) * torch.sigmoid(self.gate_a(z)) * m
        b = self.proj_b(z) * torch.sigmoid(self.gate_b(z)) * m
        tri = torch.einsum("bikc,bjkc->bijc", a, b)
        update = self.out_proj(self.out_norm(tri)) * torch.sigmoid(self.out_gate(z))
        return pair + update


class InvariantPointAttentionBlock(nn.Module):
    def __init__(
        self,
        node_dim: int,
        pair_dim: int,
        n_heads: int = 8,
        n_q_pts: int = 4,
        n_v_pts: int = 8,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = node_dim // n_heads
        self.n_q_pts = n_q_pts
        self.n_v_pts = n_v_pts

        self.q_scalar = nn.Linear(node_dim, node_dim, bias=False)
        self.k_scalar = nn.Linear(node_dim, node_dim, bias=False)
        self.v_scalar = nn.Linear(node_dim, node_dim, bias=False)

        self.q_pts = nn.Linear(node_dim, n_heads * n_q_pts * 3)
        self.k_pts = nn.Linear(node_dim, n_heads * n_q_pts * 3)
        self.v_pts = nn.Linear(node_dim, n_heads * n_v_pts * 3)

        self.pair_bias = nn.Linear(pair_dim, n_heads, bias=False)
        self.head_gamma_raw = nn.Parameter(torch.zeros(n_heads))

        out_in = node_dim + n_heads * n_v_pts * 4
        self.out_proj = nn.Linear(out_in, node_dim)
        self.norm1 = nn.LayerNorm(node_dim)
        self.ffn = nn.Sequential(
            nn.Linear(node_dim, node_dim * 2),
            nn.GELU(),
            nn.Linear(node_dim * 2, node_dim),
        )
        self.norm2 = nn.LayerNorm(node_dim)

        # Equivariant backbone frame update head: predicts delta quaternion (3-vec) + local delta translation
        self.frame_update = nn.Linear(node_dim, 6)
        nn.init.zeros_(self.frame_update.weight)
        nn.init.zeros_(self.frame_update.bias)

    def forward(
        self,
        node: torch.Tensor,
        pair: torch.Tensor,
        rots: torch.Tensor,
        trans: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n, _ = node.shape
        q_s = self.q_scalar(node).view(bsz, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k_s = self.k_scalar(node).view(bsz, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v_s = self.v_scalar(node).view(bsz, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        q_p_loc = self.q_pts(node).view(bsz, n, self.n_heads, self.n_q_pts, 3)
        k_p_loc = self.k_pts(node).view(bsz, n, self.n_heads, self.n_q_pts, 3)
        v_p_loc = self.v_pts(node).view(bsz, n, self.n_heads, self.n_v_pts, 3)

        q_p = apply_rigid(rots, trans, q_p_loc).permute(0, 2, 1, 3, 4)
        k_p = apply_rigid(rots, trans, k_p_loc).permute(0, 2, 1, 3, 4)
        v_p = apply_rigid(rots, trans, v_p_loc).permute(0, 2, 1, 3, 4)

        p_bias = self.pair_bias(pair).permute(0, 3, 1, 2)
        gamma = F.softplus(self.head_gamma_raw)

        out_s, out_p_glob = fused_ipa_attention(
            q_s, k_s, v_s, q_p, k_p, v_p, p_bias, gamma, mask
        )

        # Map aggregated global 3D value points back into local residue frames (SE(3)-invariant!)
        out_p_loc = invert_apply_rigid(rots, trans, out_p_glob.permute(0, 2, 1, 3, 4))
        out_p_norm = torch.sqrt((out_p_loc ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        pt_feats = torch.cat([out_p_loc, out_p_norm], dim=-1).reshape(bsz, n, -1)
        scalar_feats = out_s.permute(0, 2, 1, 3).reshape(bsz, n, -1)

        node = self.norm1(node + self.out_proj(torch.cat([scalar_feats, pt_feats], dim=-1)))
        node = self.norm2(node + self.ffn(node))

        # Compose equivariant SE(3) rigid frame update
        delta = self.frame_update(node) * mask.unsqueeze(-1)
        ones = torch.ones((bsz, n, 1), device=node.device, dtype=node.dtype)
        delta_rot = quat_to_rot_matrix(torch.cat([ones, delta[..., :3]], dim=-1))
        delta_trans = delta[..., 3:]

        new_rots = torch.einsum("bnij,bnjk->bnik", rots, delta_rot)
        new_trans = trans + torch.einsum("bnij,bnj->bni", rots, delta_trans)
        return node, new_rots, new_trans


class SE3ProteinDiffusionNet(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        node_dim = cfg["node_dim"]
        pair_dim = cfg["pair_dim"]
        self.time_embed = SinusoidalTimestepEmbedder(cfg["time_embed_dim"])
        self.node_init = nn.Linear(cfg["time_embed_dim"] + 16, node_dim)
        self.pair_init = nn.Linear(32 + 16, pair_dim)

        self.ipa_blocks = nn.ModuleList(
            [
                InvariantPointAttentionBlock(
                    node_dim=node_dim,
                    pair_dim=pair_dim,
                    n_heads=cfg["ipa_heads"],
                    n_q_pts=cfg["ipa_query_points"],
                    n_v_pts=cfg["ipa_value_points"],
                )
                for _ in range(cfg["n_blocks"])
            ]
        )
        self.pair_updates = nn.ModuleList(
            [TriangleMultiplicativeUpdate(pair_dim, hidden_dim=pair_dim // 2) for _ in range(cfg["n_blocks"] // 2)]
        )
        self.distogram_head = nn.Linear(pair_dim, 32)

    def _build_pair_features(
        self,
        res_idx: torch.Tensor,
        trans: torch.Tensor,
        self_cond_trans: Optional[torch.Tensor],
    ) -> torch.Tensor:
        rel_seq = (res_idx.unsqueeze(2) - res_idx.unsqueeze(1)).clamp(-16, 15) + 16
        rel_oh = F.one_hot(rel_seq.long(), num_classes=32).float()

        ref_t = self_cond_trans if self_cond_trans is not None else trans
        dists = torch.cdist(ref_t, ref_t).unsqueeze(-1)
        rbf_centers = torch.linspace(2.0, 22.0, 16, device=trans.device).view(1, 1, 1, 16)
        rbf = torch.exp(-0.5 * ((dists - rbf_centers) / 1.5) ** 2)
        return self.pair_init(torch.cat([rel_oh, rbf], dim=-1))

    def forward(
        self,
        noisy_rots: torch.Tensor,
        noisy_trans: torch.Tensor,
        res_idx: torch.Tensor,
        timesteps: torch.Tensor,
        mask: torch.Tensor,
        self_cond_trans: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, n = res_idx.shape
        t_emb = self.time_embed(timesteps).unsqueeze(1).expand(bsz, n, -1)
        seq_pos = torch.linspace(0.0, 1.0, 16, device=res_idx.device)
        pos_enc = torch.sin(res_idx.unsqueeze(-1).float() * seq_pos)
        node = self.node_init(torch.cat([t_emb, pos_enc], dim=-1)) * mask.unsqueeze(-1)

        pair = self._build_pair_features(res_idx, noisy_trans, self_cond_trans)
        pair_mask = mask.unsqueeze(1) * mask.unsqueeze(2)

        rots, trans = noisy_rots, noisy_trans
        for idx, block in enumerate(self.ipa_blocks):
            node, rots, trans = block(node, pair, rots, trans, mask)
            if idx % 2 == 1:
                pair = self.pair_updates[idx // 2](pair, pair_mask)

        return {
            "pred_rots": rots,
            "pred_trans": trans,
            "distogram_logits": self.distogram_head(pair),
        }
