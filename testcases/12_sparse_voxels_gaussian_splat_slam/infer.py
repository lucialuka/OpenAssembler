from __future__ import annotations

import argparse
from pathlib import Path

import torch

from models.architecture import DynamicVoxelGaussianSLAM, se3_exp_map


class OnlineDynamicSLAMRenderer:
    """Online keyframe pose tracker + real-time dynamic 3DGS novel-view renderer."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = DynamicVoxelGaussianSLAM(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def track_frame_pose(
        self,
        obs_rgb: torch.Tensor,
        obs_depth: torch.Tensor,
        init_pose: torch.Tensor,
        intrinsics: torch.Tensor,
        t_norm: float,
        iters: int = 12,
    ) -> torch.Tensor:
        """Photometric + depth Gauss-Newton style pose optimization on se(3)."""
        twist = torch.zeros(6, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([twist], lr=1.5e-2)
        h, w = obs_rgb.shape[-2:]
        t_tensor = torch.tensor(t_norm, device=self.device, dtype=torch.float32)

        for _ in range(iters):
            opt.zero_grad()
            cur_pose = init_pose.to(self.device) @ se3_exp_map(twist)
            out = self.model.project_and_rasterize(cur_pose, intrinsics.to(self.device), t_tensor, h, w)
            loss = (out["rgb"] - obs_rgb.to(self.device)).abs().mean() + 0.5 * (out["depth"] - obs_depth.to(self.device)).abs().mean()
            loss.backward()
            opt.step()

        return (init_pose.to(self.device) @ se3_exp_map(twist.detach())).detach()

    @torch.inference_mode()
    def render_trajectory(self, num_views: int, out_dir: str) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        h = self.cfg["data"]["image_height"]
        w = self.cfg["data"]["image_width"]
        intrinsics = torch.tensor(
            [[w * 0.9, 0.0, w * 0.5], [0.0, w * 0.9, h * 0.5], [0.0, 0.0, 1.0]],
            device=self.device,
        )
        for i in range(num_views):
            t_norm = torch.tensor(i / max(num_views - 1, 1), device=self.device)
            pose = torch.eye(4, device=self.device)
            pose[0, 3] = 0.4 * torch.sin(t_norm * 3.14159)
            out = self.model.project_and_rasterize(pose, intrinsics, t_norm, h, w)
            torch.save({"rgb": out["rgb"].cpu(), "depth": out["depth"].cpu()}, out_path / f"frame_{i:04d}.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="renders")
    parser.add_argument("--render_views", type=int, default=30)
    args = parser.parse_args()
    renderer = OnlineDynamicSLAMRenderer(args.checkpoint)
    renderer.render_trajectory(args.render_views, args.out_dir)


if __name__ == "__main__":
    main()
