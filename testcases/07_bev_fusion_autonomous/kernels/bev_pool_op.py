"""PyTorch autograd interface for BEVPool v2 interval-sorted frustum splatting."""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import bev_pool_v2_cuda as _bev_cuda
except ImportError:
    _bev_cuda = None


def compute_intervals(ranks_bev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Identify contiguous intervals of identical sorted BEV cell indices."""
    if ranks_bev.numel() == 0:
        empty = torch.empty(0, dtype=torch.int32, device=ranks_bev.device)
        return empty, empty
    kept = torch.ones_like(ranks_bev, dtype=torch.bool)
    kept[1:] = ranks_bev[1:] != ranks_bev[:-1]
    starts = torch.nonzero(kept, as_tuple=False).squeeze(-1).to(torch.int32)
    ends = torch.cat(
        [starts[1:], torch.tensor([ranks_bev.numel()], dtype=torch.int32, device=ranks_bev.device)]
    )
    return starts, ends - starts


class BEVPoolV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        depth: torch.Tensor,
        feat: torch.Tensor,
        ranks_depth: torch.Tensor,
        ranks_feat: torch.Tensor,
        ranks_bev: torch.Tensor,
        interval_starts: torch.Tensor,
        interval_lengths: torch.Tensor,
        out_bev_cells: int,
    ) -> torch.Tensor:
        out = _bev_cuda.forward(
            depth.contiguous().float(),
            feat.contiguous().float(),
            ranks_depth.contiguous().int(),
            ranks_feat.contiguous().int(),
            ranks_bev.contiguous().int(),
            interval_starts.contiguous().int(),
            interval_lengths.contiguous().int(),
            out_bev_cells,
        )
        ctx.save_for_backward(depth, feat, ranks_depth, ranks_feat, ranks_bev)
        ctx.orig_dtype = feat.dtype
        return out.to(feat.dtype)

    @staticmethod
    def backward(ctx, out_grad: torch.Tensor):
        depth, feat, ranks_depth, ranks_feat, ranks_bev = ctx.saved_tensors
        d_depth, d_feat = _bev_cuda.backward(
            out_grad.contiguous().float(),
            depth.contiguous().float(),
            feat.contiguous().float(),
            ranks_depth.contiguous().int(),
            ranks_feat.contiguous().int(),
            ranks_bev.contiguous().int(),
        )
        dt = ctx.orig_dtype
        return d_depth.to(dt), d_feat.to(dt), None, None, None, None, None, None


def bev_pool_v2(
    depth: torch.Tensor,
    feat: torch.Tensor,
    ranks_depth: torch.Tensor,
    ranks_feat: torch.Tensor,
    ranks_bev: torch.Tensor,
    batch_size: int,
    bev_h: int,
    bev_w: int,
) -> torch.Tensor:
    """Splats camera frustum features onto [B, C, BevH, BevW] grid."""
    order = torch.argsort(ranks_bev)
    r_bev = ranks_bev[order]
    r_depth = ranks_depth[order]
    r_feat = ranks_feat[order]

    out_cells = batch_size * bev_h * bev_w
    channels = feat.size(-1)

    if _bev_cuda is not None and depth.is_cuda:
        starts, lengths = compute_intervals(r_bev)
        flat_out = BEVPoolV2Fn.apply(
            depth.reshape(-1),
            feat.reshape(-1, channels),
            r_depth,
            r_feat,
            r_bev,
            starts,
            lengths,
            out_cells,
        )
    else:
        flat_depth = depth.reshape(-1)
        flat_feat = feat.reshape(-1, channels)
        weighted = flat_feat[r_feat.long()] * flat_depth[r_depth.long()].unsqueeze(-1)
        flat_out = torch.zeros((out_cells, channels), device=feat.device, dtype=feat.dtype)
        flat_out.index_add_(0, r_bev.long(), weighted)

    return flat_out.view(batch_size, bev_h, bev_w, channels).permute(0, 3, 1, 2).contiguous()
