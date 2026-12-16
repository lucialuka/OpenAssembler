"""Heterogeneous Multi-View Camera + LiDAR PointPillars + Temporal BEV Fusion Network."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.bev_pool_op import bev_pool_v2


class CameraFPNStream(nn.Module):
    """Multi-view camera encoder predicting semantic features and discrete frustum depth."""

    def __init__(self, out_channels: int = 128, depth_bins: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.depth_head = nn.Conv2d(256, depth_bins, kernel_size=1)
        self.feat_head = nn.Conv2d(256, out_channels, kernel_size=1)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # images: [B, N_cam, 3, H, W]
        bsz, n_cam, c, h, w = images.shape
        x = self.stem(images.view(bsz * n_cam, c, h, w))
        _, _, fh, fw = x.shape
        depth_logits = self.depth_head(x).view(bsz, n_cam, -1, fh, fw)
        feats = self.feat_head(x).view(bsz, n_cam, -1, fh, fw)
        return depth_logits, feats


class LiDARPointPillarStream(nn.Module):
    """Scatters variable-length 3D point clouds into dense 2D BEV pillar embeddings."""

    def __init__(
        self,
        in_dim: int = 5,
        out_channels: int = 128,
        x_range: Tuple[float, float] = (-51.2, 51.2),
        y_range: Tuple[float, float] = (-51.2, 51.2),
        bev_h: int = 128,
        bev_w: int = 128,
    ) -> None:
        super().__init__()
        self.x_range = x_range
        self.y_range = y_range
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim + 2, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, points_list: List[torch.Tensor], device: torch.device) -> torch.Tensor:
        bsz = len(points_list)
        dx = (self.x_range[1] - self.x_range[0]) / self.bev_w
        dy = (self.y_range[1] - self.y_range[0]) / self.bev_h
        out_dim = self.point_mlp[-3].out_features
        bev_canvas = torch.zeros((bsz, out_dim, self.bev_h, self.bev_w), device=device)

        for b, pts in enumerate(points_list):
            pts = pts.to(device)
            gx = ((pts[:, 0] - self.x_range[0]) / dx).long()
            gy = ((pts[:, 1] - self.y_range[0]) / dy).long()
            valid = (gx >= 0) & (gx < self.bev_w) & (gy >= 0) & (gy < self.bev_h)
            if not bool(valid.any()):
                continue
            v_pts = pts[valid]
            gx = gx[valid]
            gy = gy[valid]
            # Local pillar sub-cell offset features
            ox = (v_pts[:, 0] - (self.x_range[0] + (gx.float() + 0.5) * dx)).unsqueeze(-1)
            oy = (v_pts[:, 1] - (self.y_range[0] + (gy.float() + 0.5) * dy)).unsqueeze(-1)
            encoded = self.point_mlp(torch.cat([v_pts, ox, oy], dim=-1))

            flat_idx = gy * self.bev_w + gx
            flat_bev = torch.zeros((self.bev_h * self.bev_w, out_dim), device=device)
            counts = torch.zeros((self.bev_h * self.bev_w, 1), device=device)
            flat_bev.index_add_(0, flat_idx, encoded)
            counts.index_add_(0, flat_idx, torch.ones((flat_idx.size(0), 1), device=device))
            flat_bev = flat_bev / counts.clamp(min=1.0)
            bev_canvas[b] = flat_bev.view(self.bev_h, self.bev_w, out_dim).permute(2, 0, 1)

        return bev_canvas


class TemporalBEVFusionBlock(nn.Module):
    """Warps historical BEV feature maps via ego-motion affine grid and fuses via cross-gating."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gate = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def warp_prev_bev(self, prev_bev: torch.Tensor, ego_delta: torch.Tensor) -> torch.Tensor:
        bsz = prev_bev.size(0)
        theta = torch.zeros((bsz, 2, 3), device=prev_bev.device, dtype=prev_bev.dtype)
        cos_y = torch.cos(-ego_delta[:, 2])
        sin_y = torch.sin(-ego_delta[:, 2])
        theta[:, 0, 0] = cos_y
        theta[:, 0, 1] = -sin_y
        theta[:, 1, 0] = sin_y
        theta[:, 1, 1] = cos_y
        theta[:, 0, 2] = -ego_delta[:, 0] / 51.2
        theta[:, 1, 2] = -ego_delta[:, 1] / 51.2
        grid = F.affine_grid(theta, prev_bev.size(), align_corners=False)
        return F.grid_sample(prev_bev, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def forward(
        self,
        curr_bev: torch.Tensor,
        prev_bev: Optional[torch.Tensor],
        ego_delta: torch.Tensor,
    ) -> torch.Tensor:
        if prev_bev is None:
            return curr_bev
        warped = self.warp_prev_bev(prev_bev, ego_delta)
        joined = torch.cat([curr_bev, warped], dim=1)
        alpha = torch.sigmoid(self.gate(joined))
        return curr_bev + alpha * self.fuse_conv(joined)


class BEVFusionNet(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        grid_cfg = cfg["sensor_rig"]["bev_grid"]
        m_cfg = cfg["model"]
        self.bev_h = grid_cfg["bev_h"]
        self.bev_w = grid_cfg["bev_w"]
        self.depth_bins = grid_cfg["depth_bins"]
        self.depth_range = tuple(grid_cfg["depth_range"])
        self.x_range = tuple(grid_cfg["x_range"])
        self.y_range = tuple(grid_cfg["y_range"])

        self.camera_stream = CameraFPNStream(m_cfg["img_feat_dim"], self.depth_bins)
        self.lidar_stream = LiDARPointPillarStream(
            in_dim=cfg["sensor_rig"]["lidar_point_dim"],
            out_channels=m_cfg["lidar_feat_dim"],
            x_range=self.x_range,
            y_range=self.y_range,
            bev_h=self.bev_h,
            bev_w=self.bev_w,
        )

        self.modal_fuser = nn.Sequential(
            nn.Conv2d(m_cfg["img_feat_dim"] + m_cfg["lidar_feat_dim"], m_cfg["bev_channels"], 3, padding=1, bias=False),
            nn.BatchNorm2d(m_cfg["bev_channels"]),
            nn.GELU(),
            nn.Conv2d(m_cfg["bev_channels"], m_cfg["bev_channels"], 3, padding=1, bias=False),
            nn.BatchNorm2d(m_cfg["bev_channels"]),
            nn.GELU(),
        )
        self.temporal_fusion = TemporalBEVFusionBlock(m_cfg["bev_channels"])

        # DETR-style 3D Object Query Decoder operating over downsampled BEV tokens
        self.bev_token_proj = nn.Conv2d(m_cfg["bev_channels"], m_cfg["bev_channels"], kernel_size=4, stride=4)
        self.object_queries = nn.Parameter(torch.randn(1, m_cfg["num_queries"], m_cfg["bev_channels"]) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=m_cfg["bev_channels"],
            nhead=8,
            dim_feedforward=m_cfg["bev_channels"] * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=m_cfg["num_decoder_layers"])
        self.cls_head = nn.Linear(m_cfg["bev_channels"], m_cfg["num_classes"])
        self.box_head = nn.Linear(m_cfg["bev_channels"], 9)  # [x,y,z,dx,dy,dz,yaw,vx,vy]

        # Dense 3D semantic occupancy head
        self.occ_head = nn.Conv2d(
            m_cfg["bev_channels"],
            m_cfg["occ_z_bins"] * m_cfg["occ_classes"],
            kernel_size=1,
        )

    def _project_frustum_indices(
        self,
        bsz: int,
        n_cam: int,
        fh: int,
        fw: int,
        cam2ego: torch.Tensor,
        intrinsics: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects every camera frustum voxel (u, v, d) into ego BEV cell coordinates."""
        ds = torch.linspace(self.depth_range[0], self.depth_range[1], self.depth_bins, device=device)
        xs = torch.linspace(0.5, fw - 0.5, fw, device=device) * 16.0
        ys = torch.linspace(0.5, fh - 0.5, fh, device=device) * 16.0

        d_grid, y_grid, x_grid = torch.meshgrid(ds, ys, xs, indexing="ij")  # [D, fh, fw]
        ones = torch.ones_like(d_grid)
        frustum = torch.stack([x_grid * d_grid, y_grid * d_grid, d_grid, ones], dim=-1)  # [D, fh, fw, 4]
        frustum = frustum.view(1, 1, -1, 4).expand(bsz, n_cam, -1, -1)

        inv_k = torch.linalg.inv(intrinsics)  # [B, N, 3, 3]
        cam_xyz = torch.einsum("bnij,bnkj->bnki", inv_k, frustum[..., :3])
        ego_xyz = torch.einsum("bnij,bnkj->bnki", cam2ego[..., :3, :3], cam_xyz) + cam2ego[..., :3, 3].unsqueeze(2)

        dx = (self.x_range[1] - self.x_range[0]) / self.bev_w
        dy = (self.y_range[1] - self.y_range[0]) / self.bev_h
        bx = ((ego_xyz[..., 0] - self.x_range[0]) / dx).long()
        by = ((ego_xyz[..., 1] - self.y_range[0]) / dy).long()
        valid = (bx >= 0) & (bx < self.bev_w) & (by >= 0) & (by < self.bev_h)

        # Build flat indices into depth [B, N, D, fh, fw] and feat [B, N, fh, fw, C]
        b_idx = torch.arange(bsz, device=device).view(bsz, 1, 1)
        n_idx = torch.arange(n_cam, device=device).view(1, n_cam, 1)
        p_idx = torch.arange(self.depth_bins * fh * fw, device=device).view(1, 1, -1)
        hw_idx = p_idx % (fh * fw)

        ranks_depth = ((b_idx * n_cam + n_idx) * (self.depth_bins * fh * fw) + p_idx)[valid].int()
        ranks_feat = ((b_idx * n_cam + n_idx) * (fh * fw) + hw_idx)[valid].int()
        ranks_bev = ((b_idx * self.bev_h + by) * self.bev_w + bx)[valid].int()
        return ranks_depth, ranks_feat, ranks_bev

    def forward(
        self,
        images: torch.Tensor,
        points: List[torch.Tensor],
        cam2ego: torch.Tensor,
        intrinsics: torch.Tensor,
        ego_delta: torch.Tensor,
        prev_bev: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, n_cam = images.shape[:2]
        depth_logits, img_feats = self.camera_stream(images)
        fh, fw = img_feats.shape[-2:]
        depth_probs = F.softmax(depth_logits, dim=2)

        r_depth, r_feat, r_bev = self._project_frustum_indices(
            bsz, n_cam, fh, fw, cam2ego, intrinsics, images.device
        )
        cam_bev = bev_pool_v2(
            depth=depth_probs,
            feat=img_feats.permute(0, 1, 3, 4, 2).contiguous(),
            ranks_depth=r_depth,
            ranks_feat=r_feat,
            ranks_bev=r_bev,
            batch_size=bsz,
            bev_h=self.bev_h,
            bev_w=self.bev_w,
        )
        lidar_bev = self.lidar_stream(points, device=images.device)

        fused_bev = self.modal_fuser(torch.cat([cam_bev, lidar_bev], dim=1))
        fused_bev = self.temporal_fusion(fused_bev, prev_bev, ego_delta)

        bev_tokens = self.bev_token_proj(fused_bev).flatten(2).transpose(1, 2)
        queries = self.object_queries.expand(bsz, -1, -1)
        decoded = self.decoder(queries, bev_tokens)

        pred_logits = self.cls_head(decoded)
        raw_boxes = self.box_head(decoded)
        # Bound box center and positive dimensions smoothly
        pred_boxes = torch.cat(
            [
                raw_boxes[..., :2].tanh() * 51.2,
                raw_boxes[..., 2:3].tanh() * 4.0,
                F.softplus(raw_boxes[..., 3:6]) + 0.2,
                raw_boxes[..., 6:7].tanh() * math.pi,
                raw_boxes[..., 7:9],
            ],
            dim=-1,
        )
        occ_logits = self.occ_head(fused_bev)

        return {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "depth_logits": depth_logits,
            "occ_logits": occ_logits,
            "bev_features": fused_bev.detach(),
        }
