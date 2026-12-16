# 09_av_flow_codec

Heterogeneous **Joint Audio-Visual Rectified Flow Matching + Residual Vector Quantized (RVQ) Neural Codec** pipeline with Dual-Stream Multimodal DiT (MMDiT) Cross-Attention and Classifier-Free Guidance ODE synthesis.

## Architecture Highlights

- **Dual-Stream Heterogeneous Encoders & Joint MMDiT**:
  - **Video Stream**: 3D Causal Spatiotemporal Conv Patchifier projecting `(T, H, W)` video clips into latent patches.
  - **Audio Stream**: Multi-scale 1D Conformer Encoder + 4-stage Residual Vector Quantizer (RVQ) learning discrete acoustic tokens alongside continuous flow latents.
  - **Joint Cross-Modal Transformer**: Modality-specific projections + adaLN-Zero timestep conditioning + unified RoPE joint self/cross attention synchronizing lip/motion dynamics with acoustic transients.
- **Custom CUDA Kernel (`kernels/fused_rvq_lookup.cu`)**: Shared-memory tiled Euclidean nearest-codebook search with warp-level argmin reduction (`__shfl_down_sync`), codebook utilization histogramming, and Straight-Through Estimator (STE) backward pass.
- **Distributed A/V Shard Loader (`data/distributed_av_loader.py`)**: Rank-sharded fault-tolerant audio-visual stream loader performing frame-accurate PTS synchronization and waveform/video chunk slicing.
- **Custom Multimodal Loss (`losses/av_multimodal_loss.py`)**: Logit-normal weighted Rectified Flow velocity matching + Multi-Resolution STFT Spectral Convergence + RVQ commitment/entropy + Temporal Audio-Visual InfoNCE synchronization loss.

## Build Custom CUDA Extension

```bash
python setup.py build_ext --inplace
```

## Distributed Training (DDP + Decoupled Flow/Codec Optimizers)

```bash
torchrun --nproc_per_node=8 train.py \
  --config configs/av_flow_large.yaml \
  --shard-dir /mnt/av_webdataset \
  --output-dir checkpoints/av_flow_codec
```

## Midpoint ODE Inference with Classifier-Free Guidance

```bash
python infer.py \
  --config configs/av_flow_large.yaml \
  --checkpoint checkpoints/av_flow_codec/step_080000.pt \
  --num-steps 32 --cfg-scale 3.5 --out-dir generated_av/
```
