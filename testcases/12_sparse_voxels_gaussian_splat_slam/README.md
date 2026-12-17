# 12_sparse_voxels_gaussian_splat_slam

Heterogeneous **Sparse Octree Submanifold ConvNet + SE(3) Lie-Algebra Pose Optimizer + Deformable HexPlane Motion Field + Differentiable 3D Gaussian Splatting Rasterizer** for dynamic metric RGB-D + IMU SLAM.

## Pipeline Highlights

- **Multi-Branch Geometry & Motion**: Combines multi-resolution spatial hash octree voxel features with a factored 4D HexPlane deformation field $(\text{XY}, \text{XZ}, \text{YZ}, \text{XT}, \text{YT}, \text{ZT})$ predicting per-Gaussian offsets $(\Delta\mu, \Delta q, \Delta s)$.
- **SE(3) Lie-Algebra Keyframe Tracking**: Jointly refines 6-DoF twist parameters $\xi \in \mathfrak{se}(3)$ with pre-integrated IMU residuals and reprojection constraints.
- **Custom CUDA Kernel (`kernels/tile_gaussian_rasterizer.cu`)**: Tile-based 16x16 forward and analytical backward alpha-compositing rasterizer using cooperative shared-memory batch loads and transmittance early termination.

## Quickstart

```bash
torchrun --nproc_per_node=4 train.py --config configs/default.yaml
python infer.py --checkpoint checkpoints/slam_final.pt --sequence data/office_dynamic_seq --render_views 60
```
