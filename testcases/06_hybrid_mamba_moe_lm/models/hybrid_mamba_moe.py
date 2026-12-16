"""Heterogeneous Hybrid Mamba-2 SSM + RoPE GQA Attention + Sparse Top-K MoE Transformer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.selective_scan_op import selective_scan
from losses.moe_auxiliary_losses import RouterStats


@dataclass
class HybridInferenceCache:
    """Stores both KV tensors (for GQA layers) and recurrent states (for Mamba-2 layers)."""

    kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    ssm_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    conv_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    seen_tokens: int = 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True)
        x_norm = x.float() * torch.rsqrt(norm + self.eps)
        return (x_norm * self.weight.float()).to(x.dtype)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    theta: float = 500000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotary positional embeddings supporting packed document position resets."""
    head_dim = q.size(-1)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device).float() / head_dim))
    freqs = torch.einsum("bl,d->bld", position_ids.float(), inv_freq)  # [B, L, D/2]
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [B, 1, L, D]
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    return (q * cos) + (_rotate(q) * sin), (k * cos) + (_rotate(k) * sin)


class Mamba2SelectiveMixer(nn.Module):
    """Selective State-Space mixer backed by custom CUDA parallel associative scan."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 64,
        expand: int = 2,
        conv_kernel: int = 4,
        use_cuda_scan: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.state_dim = state_dim
        self.conv_kernel = conv_kernel
        self.use_cuda_scan = use_cuda_scan

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=self.d_inner,
        )
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.bc_proj = nn.Linear(self.d_inner, state_dim * 2, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state_dim + 1).float()).repeat(self.d_inner, 1))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        cache: Optional[HybridInferenceCache] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_branch, z_gate = xz.chunk(2, dim=-1)

        x_t = x_branch.transpose(1, 2)  # [B, D_in, L]
        if cache is not None and layer_idx in cache.conv_states:
            conv_buf = torch.cat([cache.conv_states[layer_idx], x_t], dim=-1)
            cache.conv_states[layer_idx] = conv_buf[:, :, -(self.conv_kernel - 1) :].detach()
            x_conv = F.silu(
                F.conv1d(conv_buf, self.conv1d.weight, self.conv1d.bias, groups=self.d_inner)
            )
        else:
            if cache is not None:
                pad_len = max(0, self.conv_kernel - 1 - seq_len)
                tail = F.pad(x_t, (pad_len, 0))[:, :, -(self.conv_kernel - 1) :]
                cache.conv_states[layer_idx] = tail.detach()
            x_conv = F.silu(self.conv1d(x_t)[..., :seq_len])

        x_flat = x_conv.transpose(1, 2)  # [B, L, D_in]
        delta = F.softplus(self.dt_proj(x_flat)).transpose(1, 2)  # [B, D_in, L]
        bc = self.bc_proj(x_flat)
        b_mat, c_mat = bc.chunk(2, dim=-1)
        b_mat = b_mat.transpose(1, 2)  # [B, N, L]
        c_mat = c_mat.transpose(1, 2)  # [B, N, L]
        A = -torch.exp(self.A_log.float())

        init_state = cache.ssm_states.get(layer_idx) if cache is not None else None
        y, next_state = selective_scan(
            x_conv,
            delta,
            A,
            b_mat,
            c_mat,
            self.D_skip,
            init_state=init_state,
            use_cuda_kernel=self.use_cuda_scan and cache is None,
        )
        if cache is not None and next_state is not None:
            cache.ssm_states[layer_idx] = next_state.detach()

        y = y.transpose(1, 2) * F.silu(z_gate)
        return self.out_proj(y)


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, rope_theta: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.rope_theta = rope_theta

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        layer_idx: int,
        cache: Optional[HybridInferenceCache] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, position_ids, theta=self.rope_theta)

        if cache is not None:
            if layer_idx in cache.kv_cache:
                prev_k, prev_v = cache.kv_cache[layer_idx]
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)
            cache.kv_cache[layer_idx] = (k.detach(), v.detach())

        k_rep = k.repeat_interleave(self.n_rep, dim=1)
        v_rep = v.repeat_interleave(self.n_rep, dim=1)

        is_causal = seq_len > 1 and cache is None
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class SparseTopKMoE(nn.Module):
    """Capacity-factored Top-K Sparse Mixture-of-Experts with noisy gating during training."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, hidden_dim) for _ in range(num_experts)])
        self.shared_expert = SwiGLUExpert(d_model, hidden_dim // 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, RouterStats]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])  # [T, D]
        n_tokens = x_flat.size(0)

        router_logits = self.router(x_flat)
        if self.training:
            router_logits = router_logits + 0.01 * torch.randn_like(router_logits)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)

        topk_weights, topk_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)).to(x.dtype)

        capacity = max(1, int(math.ceil((n_tokens * self.top_k / self.num_experts) * self.capacity_factor)))
        output = self.shared_expert(x_flat)

        for expert_id, expert in enumerate(self.experts):
            token_mask = topk_indices == expert_id  # [T, K]
            tok_positions, slot_positions = torch.nonzero(token_mask, as_tuple=True)
            if tok_positions.numel() == 0:
                continue
            if self.training and tok_positions.numel() > capacity:
                tok_positions = tok_positions[:capacity]
                slot_positions = slot_positions[:capacity]
            expert_in = x_flat[tok_positions]
            expert_out = expert(expert_in)
            weights = topk_weights[tok_positions, slot_positions].unsqueeze(-1)
            output.index_add_(0, tok_positions, expert_out * weights)

        stats = RouterStats(
            router_logits=router_logits,
            expert_indices=topk_indices,
            router_probs=router_probs,
        )
        return output.view(orig_shape), stats


class HybridBlock(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int, mixer_kind: str, use_moe: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_kind = mixer_kind
        self.use_moe = use_moe

        d_model = cfg["d_model"]
        self.norm1 = RMSNorm(d_model, cfg["rms_norm_eps"])
        if mixer_kind == "M":
            self.mixer = Mamba2SelectiveMixer(
                d_model=d_model,
                state_dim=cfg["ssm_state_dim"],
                expand=cfg["ssm_expand"],
                conv_kernel=cfg["ssm_conv_kernel"],
            )
        else:
            self.mixer = GroupedQueryAttention(
                d_model=d_model,
                n_heads=cfg["n_heads"],
                n_kv_heads=cfg["n_kv_heads"],
                rope_theta=cfg["rope_theta"],
            )

        self.norm2 = RMSNorm(d_model, cfg["rms_norm_eps"])
        if use_moe:
            self.ffn = SparseTopKMoE(
                d_model=d_model,
                hidden_dim=cfg["expert_hidden_dim"],
                num_experts=cfg["num_experts"],
                top_k=cfg["top_k_experts"],
                capacity_factor=cfg["expert_capacity_factor"],
            )
        else:
            self.ffn = SwiGLUExpert(d_model, cfg["expert_hidden_dim"])

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[HybridInferenceCache] = None,
    ) -> Tuple[torch.Tensor, Optional[RouterStats]]:
        h = self.norm1(x)
        if self.mixer_kind == "M":
            x = x + self.mixer(h, self.layer_idx, cache=cache)
        else:
            x = x + self.mixer(h, position_ids, self.layer_idx, cache=cache)

        h2 = self.norm2(x)
        if self.use_moe:
            ffn_out, stats = self.ffn(h2)
            return x + ffn_out, stats
        return x + self.ffn(h2), None


class HybridMambaMoELM(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d_model = cfg["d_model"]
        schedule = cfg["layer_schedule"]

        self.embed_tokens = nn.Embedding(cfg["vocab_size"], d_model)
        self.layers = nn.ModuleList(
            [
                HybridBlock(
                    cfg=cfg,
                    layer_idx=i,
                    mixer_kind=schedule[i % len(schedule)],
                    use_moe=(i % cfg["moe_every_n_layers"] == 1),
                )
                for i in range(cfg["n_layers"])
            ]
        )
        self.final_norm = RMSNorm(d_model, cfg["rms_norm_eps"])
        self.lm_head = nn.Linear(d_model, cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        # Multi-Token Prediction (MTP) auxiliary projection heads for speculative training
        self.mtp_heads = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(d_model, cfg["rms_norm_eps"]),
                    nn.Linear(d_model, d_model, bias=False),
                    nn.SiLU(),
                )
                for _ in range(cfg.get("mtp_horizon", 0))
            ]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[HybridInferenceCache] = None,
        return_mtp: bool = False,
    ) -> Dict[str, object]:
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            start_pos = cache.seen_tokens if cache is not None else 0
            position_ids = (
                torch.arange(start_pos, start_pos + seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )

        x = self.embed_tokens(input_ids)
        router_stats: List[RouterStats] = []
        for layer in self.layers:
            x, stats = layer(x, position_ids, cache=cache)
            if stats is not None:
                router_stats.append(stats)

        if cache is not None:
            cache.seen_tokens += seq_len

        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)

        mtp_logits: List[torch.Tensor] = []
        if return_mtp and self.mtp_heads:
            h_mtp = hidden
            for head in self.mtp_heads:
                h_mtp = h_mtp + head(h_mtp)
                mtp_logits.append(self.lm_head(h_mtp))

        return {
            "logits": logits,
            "router_stats": router_stats,
            "mtp_logits": mtp_logits,
        }
