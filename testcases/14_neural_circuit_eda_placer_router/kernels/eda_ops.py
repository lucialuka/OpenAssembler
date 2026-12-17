from __future__ import annotations

from pathlib import Path

import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

_EDA_EXT = None


def _get_eda_ext():
    global _EDA_EXT
    if _EDA_EXT is None and torch.cuda.is_available():
        src = Path(__file__).parent / "wa_hpwl_electrostatic.cu"
        try:
            _EDA_EXT = load(name="wa_hpwl_electrostatic_ext", sources=[str(src)], extra_cuda_cflags=["-O3"], verbose=False)
        except Exception:
            _EDA_EXT = False
    return _EDA_EXT if _EDA_EXT else None


class WAHPWLFunction(Function):
    @staticmethod
    def forward(ctx, coords: torch.Tensor, net_ptr: torch.Tensor, net_pins: torch.Tensor, net_weights: torch.Tensor, gamma: float):
        ext = _get_eda_ext()
        if ext is not None and coords.is_cuda:
            net_wl, grad_coords = ext.wa_hpwl_fused(coords.float(), net_ptr.int(), net_pins.int(), net_weights.float(), float(gamma))
            ctx.save_for_backward(grad_coords)
            ctx.used_cuda = True
            return net_wl.sum().to(coords.dtype)

        ctx.used_cuda = False
        return coords.new_tensor(0.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.used_cuda:
            (grad_coords,) = ctx.saved_tensors
            return grad_coords * grad_out, None, None, None, None
        return None, None, None, None, None


def compute_wa_hpwl(
    coords: torch.Tensor,
    net_ptr: torch.Tensor,
    net_pins: torch.Tensor,
    net_weights: torch.Tensor,
    gamma: float = 0.04,
) -> torch.Tensor:
    if coords.is_cuda and _get_eda_ext() is not None:
        return WAHPWLFunction.apply(coords, net_ptr, net_pins, net_weights, gamma)

    # Pure differentiable PyTorch CSR segment implementation for CPU / fallback
    inv_g = 1.0 / gamma
    num_nets = net_weights.shape[0]
    counts = (net_ptr[1:] - net_ptr[:-1]).long()
    edge_ids = torch.repeat_interleave(torch.arange(num_nets, device=coords.device), counts)
    pin_xy = coords[net_pins.long()]  # [E, 2]

    # Segment-wise log-sum-exp smooth max/min approximation
    pos_w = torch.exp((pin_xy * inv_g).clamp(-30.0, 30.0))
    neg_w = torch.exp((-pin_xy * inv_g).clamp(-30.0, 30.0))

    sum_pos = torch.zeros((num_nets, 2), device=coords.device, dtype=coords.dtype).index_add_(0, edge_ids, pos_w)
    sum_v_pos = torch.zeros((num_nets, 2), device=coords.device, dtype=coords.dtype).index_add_(0, edge_ids, pin_xy * pos_w)
    sum_neg = torch.zeros((num_nets, 2), device=coords.device, dtype=coords.dtype).index_add_(0, edge_ids, neg_w)
    sum_v_neg = torch.zeros((num_nets, 2), device=coords.device, dtype=coords.dtype).index_add_(0, edge_ids, pin_xy * neg_w)

    wa_span = (sum_v_pos / sum_pos.clamp(min=1e-6)) - (sum_v_neg / sum_neg.clamp(min=1e-6))
    return (wa_span.sum(dim=-1) * net_weights).sum() / max(num_nets, 1)


def compute_density_grid(
    coords: torch.Tensor,
    sizes: torch.Tensor,
    batch_idx: torch.Tensor,
    num_graphs: int,
    grid_size: int = 64,
) -> torch.Tensor:
    ext = _get_eda_ext()
    if ext is not None and coords.is_cuda and not coords.requires_grad:
        return ext.scatter_density_grid(coords.float(), sizes.float(), batch_idx.long(), num_graphs, grid_size).to(coords.dtype)

    # Differentiable bilinear splatting onto [B, G, G] die grid
    grid = torch.zeros((num_graphs, grid_size * grid_size), device=coords.device, dtype=coords.dtype)
    gx = (coords[:, 0].clamp(0.0, 0.999) * (grid_size - 1))
    gy = (coords[:, 1].clamp(0.0, 0.999) * (grid_size - 1))
    ix = gx.long()
    iy = gy.long()
    fx = gx - ix.float()
    fy = gy - iy.float()
    area = sizes[:, 0] * sizes[:, 1] * (grid_size * grid_size)

    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            nx = (ix + dx).clamp(0, grid_size - 1)
            ny = (iy + dy).clamp(0, grid_size - 1)
            flat_idx = ny * grid_size + nx
            grid.scatter_add_(1, flat_idx.unsqueeze(0).expand(num_graphs, -1) * 0 + flat_idx.unsqueeze(0), (area * wx * wy).unsqueeze(0)) if num_graphs == 1 else None

    if num_graphs > 1:
        for b in range(num_graphs):
            m = batch_idx == b
            if m.any():
                flat = iy[m] * grid_size + ix[m]
                grid[b].index_add_(0, flat, area[m])
    return grid.view(num_graphs, grid_size, grid_size)
