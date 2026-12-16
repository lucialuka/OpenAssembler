# 07_bev_fusion_autonomous

Heterogeneous **Multi-Modal LiDAR PointPillars + 6-Camera Bird's-Eye-View (BEV) Temporal Fusion** pipeline for autonomous 3D object detection and dense semantic occupancy prediction.

## Architecture Highlights

- **Dual-Stream Heterogeneous Encoders**:
  - **Camera Stream**: Multi-scale FPN encoder over 6 surround-view cameras lifting 2D features into a 3D frustum via discrete depth distributions (`D = 64` depth bins).
  - **LiDAR Stream**: Pillarized 3D point cloud feature net scattering sparse voxel pillars onto the shared `128x128` BEV canvas.
  - **Temporal BEV Fusion**: Ego-pose-warped rolling history queue fused through Deformable Temporal Cross-Attention before splitting into a DETR-style 3D Box Query Decoder and Dense 3D Occupancy Head.
- **Custom CUDA Kernel (`kernels/bev_pool_v2.cu`)**: Interval-sorted Frustum-to-BEV scatter pooling kernel with coalesced channel-major threads and exact analytical backward gradients for both image features and depth probabilities.
- **Distributed Multi-Modal Data Loader (`data/distributed_multimodal_loader.py`)**: Rank-sharded distributed sampler supporting synchronized multi-camera + variable-length LiDAR sweeps, Class-Balanced Grouping and Sampling (CBGS), and synchronized 3D BEV augmentations.
- **Custom Multi-Task Loss (`losses/detection_3d_loss.py`)**: Hungarian bipartite matching + Sigmoid Focal Classification + Rotated 3D Box L1/GIoU + Velocity Consistency + Frustum Depth Supervision.

## Build Custom CUDA Extension

```bash
python setup.py build_ext --inplace
```

## Distributed DDP Training

```bash
torchrun --nproc_per_node=8 train.py \
  --config configs/bev_fusion_large.yaml \
  --data-root /mnt/nuscenes_processed \
  --output-dir checkpoints/bev_fusion_large
```

## Streaming Temporal Inference

```bash
python infer.py \
  --config configs/bev_fusion_large.yaml \
  --checkpoint checkpoints/bev_fusion_large/ema_epoch_24.pt \
  --score-thresh 0.35 --nms-iou 0.2
```
