from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.rasterizer_wrapper import rasterize_gaussians


def se3_exp_map(twist: torch.Tensor) -> torch.Tensor:
    """Maps se(3) twist [..., 6] = (v, omega) to rigid transform SE(3) [..., 4, 4] via Rodrigues formula."""
    v = twist[..., :3]
    w = twist[..., 3:]
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-6)
    k = w / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zeros = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zeros, -kz, ky], dim=-1),
            torch.stack([kz, zeros, -kx], dim=-1),
            torch.stack([-ky, kx, zeros], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=twist.device, dtype=twist.dtype).expand_as(K)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    R = eye + sin_t * K + (1.0 - cos_t) * (K @ K)

    T = torch.zeros(*twist.shape[:-1], 4, 4, device=twist.device, dtype=twist.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = v
    T[..., 3, 3] = 1.0
    return T


class SparseOctreeHashEncoder(nn.Module):
    """Multi-resolution spatial-hash sparse voxel prior encoder."""

    def __init__(self, hash_size: int = 131072, feat_dim: int = 32, levels: int = 4) -> None:
        super().__init__()
        self.hash_size = hash_size
        self.levels = levels
        self.tables = nn.ModuleList([nn.Embedding(hash_size, feat_dim // levels) for _ in range(levels)])
        for tbl in self.tables:
            nn.init.uniform_(tbl.weight, -1e-3, 1e-3)
        self.register_buffer("primes", torch.tensor([1, 2654435761, 805459861], dtype=torch.long))
        self.resolutions = [16, 32, 64, 128]

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        # xyz: [N, 3]
        feats = []
        for tbl, res in zip(self.tables, self.resolutions):
            grid = torch.floor(xyz * res).long()
            hashed = ((grid[:, 0] * self.primes[0]) ^ (grid[:, 1] * self.primes[1]) ^ (grid[:, 2] * self.primes[2])) % self.hash_size
            feats.append(tbl(hashed.abs()))
        return torch.cat(feats, dim=-1)


class DeformableHexPlaneField(nn.Module):
    """4D factored HexPlane neural deformation field predicting dynamic Gaussian offsets."""

    def __init__(self, res: list[int], plane_dim: int, voxel_dim: int, hidden_dim: int) -> None:
        super().__init__()
        rx, ry, rz, rt = res
        self.planes = nn.ParameterList(
            [
                nn.Parameter(torch.randn(1, plane_dim, rx, ry) * 0.02),
                nn.Parameter(torch.randn(1, plane_dim, rx, rz) * 0.02),
                nn.Parameter(torch.randn(1, plane_dim, ry, rz) * 0.02),
                nn.Parameter(torch.randn(1, plane_dim, rx, rt) * 0.02),
                nn.Parameter(torch.randn(1, plane_dim, ry, rt) * 0.02),
                nn.Parameter(torch.randn(1, plane_dim, rz, rt) * 0.02),
            ]
        )
        self.mlp = nn.Sequential(
            nn.Linear(plane_dim * 3 + voxel_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.delta_xyz = nn.Linear(hidden_dim, 3)
        self.delta_scale = nn.Linear(hidden_dim, 3)
        self.delta_rot = nn.Linear(hidden_dim, 4)

    def _sample_plane(self, plane: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        grid = torch.stack([u, v], dim=-1).view(1, -1, 1, 2).clamp(-1.0, 1.0)
        sampled = F.grid_sample(plane, grid, align_corners=True, padding_mode="border")
        return sampled.squeeze(0).squeeze(-1).transpose(0, 1)

    def forward(self, xyz: torch.Tensor, t_scalar: torch.Tensor, voxel_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = xyz.shape[0]
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        t = t_scalar.expand(n)
        f_xy = self._sample_plane(self.planes[0], x, y) * self._sample_plane(self.planes[5], z, t)
        f_xz = self._sample_plane(self.planes[1], x, z) * self._sample_plane(self.planes[4], y, t)
        f_yz = self._sample_plane(self.planes[2], y, z) * self._sample_plane(self.planes[3], x, t)
        h = self.mlp(torch.cat([f_xy, f_xz, f_yz, voxel_feat], dim=-1))
        return 0.1 * torch.tanh(self.delta_xyz(h)), 0.1 * torch.tanh(self.delta_scale(h)), 0.05 * self.delta_rot(h)


class DynamicVoxelGaussianSLAM(nn.Module):
    """
    Heterogeneous dynamic 3D Gaussian Splatting SLAM model with:
      - Sparse octree spatial-hash geometric prior
      - 4D HexPlane non-rigid deformation field
      - SE(3) Lie-algebra pose refinement graph
      - Custom CUDA tile rasterizer
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        mcfg = cfg["model"]
        n = mcfg["num_gaussians"]
        self.means3d = nn.Parameter(torch.randn(n, 3) * 0.8 + torch.tensor([0.0, 0.0, 3.5]))
        self.log_scales = nn.Parameter(torch.full((n, 3), -2.6))
        self.quats = nn.Parameter(torch.cat([torch.ones(n, 1), torch.zeros(n, 3)], dim=-1))
        self.sh_dc = nn.Parameter(torch.randn(n, 3) * 0.25)
        self.raw_opacity = nn.Parameter(torch.full((n,), -1.2))

        self.voxel_encoder = SparseOctreeHashEncoder(mcfg["voxel_hash_size"], mcfg["voxel_feat_dim"])
        self.hexplane = DeformableHexPlaneField(
            mcfg["hexplane_res"], mcfg["hexplane_dim"], mcfg["voxel_feat_dim"], mcfg["deform_hidden"]
        )
        # Learnable pose-residual predictor conditioned on IMU twist
        self.pose_refiner = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 6))

    def project_and_rasterize(
        self,
        pose_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        t_norm: torch.Tensor,
        height: int,
        width: int,
    ) -> Dict[str, torch.Tensor]:
        voxel_feat = self.voxel_encoder(self.means3d)
        d_xyz, d_scale, d_rot = self.hexplane(self.means3d, t_norm, voxel_feat)

        xyz_t = self.means3d + d_xyz
        scales_t = torch.exp((self.log_scales + d_scale).clamp(-6.0, 1.5))
        opacity = torch.sigmoid(self.raw_opacity)
        colors = torch.sigmoid(self.sh_dc)

        # World-to-camera projection
        w2c = torch.linalg.inv(pose_c2w)
        pts_cam = (xyz_t @ w2c[:3, :3].T) + w2c[:3, 3]
        valid = pts_cam[:, 2] > 0.25
        pts_cam = pts_cam[valid]
        scales_v = scales_t[valid]
        opacity_v = opacity[valid]
        colors_v = colors[valid]

        # Front-to-back depth sort for alpha compositing
        order = torch.argsort(pts_cam[:, 2])
        pts_cam = pts_cam[order]
        scales_v = scales_v[order]
        opacity_v = opacity_v[order]
        colors_v = colors_v[order]

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        z = pts_cam[:, 2].clamp(min=0.25)
        u = fx * pts_cam[:, 0] / z + cx
        v = fy * pts_cam[:, 1] / z + cy
        means2d = torch.stack([u, v], dim=-1)

        # Project anisotropic 3D scale to 2D conic inverse covariance
        sx = (scales_v[:, 0] * fx / z).clamp(min=0.8, max=40.0)
        sy = (scales_v[:, 1] * fy / z).clamp(min=0.8, max=40.0)
        conic = torch.stack([1.0 / (sx * sx), torch.zeros_like(sx), 1.0 / (sy * sy)], dim=-1)

        rgb, depth = rasterize_gaussians(means2d, conic, colors_v, z, opacity_v, height, width)
        return {
            "rgb": rgb.permute(2, 0, 1),
            "depth": depth.unsqueeze(0),
            "scales": scales_t,
            "opacity": opacity,
            "d_xyz": d_xyz,
        }

    def forward(self, chunk) -> Dict[str, torch.Tensor]:
        # Optimize first sequence in batch across two keyframe timestamps for memory efficiency
        b, t_len, _, h, w = chunk.rgb.shape
        key_idx = [0, t_len // 2, t_len - 1]
        pred_rgbs, pred_depths, d_xyz_seq = [], [], []

        delta_twists = self.pose_refiner(chunk.imu_delta_pose[0])  # [T-1, 6]
        pose_residuals = se3_exp_map(delta_twists)

        for k in key_idx:
            pose = chunk.init_poses[0, k]
            if k > 0:
                pose = pose @ pose_residuals[k - 1]
            out = self.project_and_rasterize(pose, chunk.intrinsics[0], chunk.timestamps[0, k], h, w)
            pred_rgbs.append(out["rgb"])
            pred_depths.append(out["depth"])
            d_xyz_seq.append(out["d_xyz"])

        return {
            "pred_rgb": torch.stack(pred_rgbs, dim=0),
            "target_rgb": chunk.rgb[0, key_idx],
            "pred_depth": torch.stack(pred_depths, dim=0),
            "target_depth": chunk.depth[0, key_idx],
            "scales": out["scales"],
            "opacity": out["opacity"],
            "d_xyz_seq": torch.stack(d_xyz_seq, dim=0),
            "delta_twists": delta_twists,
            "imu_twists": chunk.imu_delta_pose[0],
        }
