"""Long-horizon autoregressive PDE rollout with Helmholtz-Hodge divergence projection."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import yaml

from data.distributed_pde_loader import DistributedNavierStokesDataset
from losses.physics_sobolev_loss import helmholtz_divergence_projection, spectral_derivatives_3d
from models.hybrid_fno_meshnet import HybridFNOMeshNet3D


@torch.inference_mode()
def run_autoregressive_rollout(
    model: HybridFNOMeshNet3D,
    init_field: torch.Tensor,
    reynolds: torch.Tensor,
    mesh_pos: torch.Tensor,
    edge_index: torch.Tensor,
    steps: int,
    dx: float,
    helmholtz_project: bool = True,
) -> tuple[torch.Tensor, list[float]]:
    cur = init_field
    trajectory = [cur[0].cpu()]
    max_divs: list[float] = []

    for _ in range(steps):
        nxt = model.step_once(cur, reynolds, mesh_pos, edge_index)
        if helmholtz_project:
            nxt = helmholtz_divergence_projection(nxt, dx=dx)
        px, py, pz = spectral_derivatives_3d(nxt, dx=dx)
        div_rms = float(torch.sqrt(((px[:, 0] + py[:, 1] + pz[:, 2]) ** 2).mean()).item())
        max_divs.append(div_rms)
        trajectory.append(nxt[0].cpu())
        cur = nxt

    return torch.stack(trajectory, dim=0), max_divs


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoregressive 3D Navier-Stokes Surrogate Inference")
    parser.add_argument("--config", type=str, default="configs/pino_3d_ns.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--rollout-steps", type=int, default=20)
    parser.add_argument("--helmholtz-project", action="store_true")
    parser.add_argument("--out-dir", type=str, default="./rollouts")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridFNOMeshNet3D(cfg).to(device).eval()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model", ckpt), strict=False)

    ds = DistributedNavierStokesDataset(
        data_dir="./ns3d_zarr",
        num_trajectories=4,
        grid_shape=tuple(cfg["pde"]["grid_shape"]),
        num_mesh_nodes=cfg["pde"]["num_mesh_nodes"],
        k_neighbors=cfg["pde"]["mesh_k_neighbors"],
        rollout_horizon=1,
    )
    sample = ds[0]
    traj, divs = run_autoregressive_rollout(
        model=model,
        init_field=sample["init_field"].unsqueeze(0).to(device),
        reynolds=sample["reynolds"].unsqueeze(0).to(device),
        mesh_pos=sample["mesh_pos"].unsqueeze(0).to(device),
        edge_index=sample["edge_index"].unsqueeze(0).to(device),
        steps=args.rollout_steps,
        dx=cfg["pde"]["dx"],
        helmholtz_project=args.helmholtz_project or cfg["inference"]["helmholtz_project"],
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "ns3d_rollout.npy")
    np.save(out_path, traj.numpy())
    print(f"Saved rollout {out_path} shape={tuple(traj.shape)} final_div_rms={divs[-1]:.2e}")


if __name__ == "__main__":
    main()
