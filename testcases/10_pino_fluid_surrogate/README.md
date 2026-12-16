# 10_pino_fluid_surrogate

Heterogeneous **Physics-Informed 3D Fourier Neural Operator (FNO) + Unstructured MeshGraphNet (MGN)** multi-scale surrogate pipeline for 3D incompressible Navier-Stokes and thermal transport PDEs.

## Architecture Highlights

- **Dual-Scale Coupled Operator Backbone**:
  - **Global Spectral Track (3D FNO)**: Factorized 3D complex Fourier convolution blocks capturing long-range pressure waves and vortex advection across periodic/domain modes.
  - **Local Boundary Track (MeshGraphNet)**: Edge-message-passing graph neural network over unstructured surface/obstacle mesh nodes coupled bi-directionally to the Eulerian 3D grid via learned interpolation bridges and Reynolds/Prandtl FiLM conditioning.
- **Custom CUDA Kernel (`kernels/fused_spectral_conv3d.cu`)**: Fused complex-valued tensor contraction (`einsum('bixyz,ioxyz->boxyz')`) operating on `float2` complex pairs with shared-memory input caching plus conjugate-transpose analytical backward kernel.
- **Distributed PDE Trajectory Loader (`data/distributed_pde_loader.py`)**: Rank-sharded distributed spatiotemporal PDE loader supporting curriculum autoregressive pushforward horizons (`K = 1 -> 4` unrolled steps) and grid-to-mesh interpolation index caching.
- **Custom Physics-Informed Loss (`losses/physics_sobolev_loss.py`)**: Relative $L_2$ + Spectral Sobolev $H^1$ gradient loss + 3D Navier-Stokes continuity ($\nabla \cdot \mathbf{u} = 0$) & momentum PDE residuals + multi-step pushforward rollout loss.

## Build Custom CUDA Extension

```bash
python setup.py build_ext --inplace
```

## Distributed Training (DDP + Pushforward Curriculum)

```bash
torchrun --nproc_per_node=8 train.py \
  --config configs/pino_3d_ns.yaml \
  --data-dir /mnt/ns3d_zarr \
  --output-dir checkpoints/pino_ns3d
```

## Long-Horizon Rollout with Helmholtz Divergence Projection

```bash
python infer.py \
  --config configs/pino_3d_ns.yaml \
  --checkpoint checkpoints/pino_ns3d/epoch_050.pt \
  --rollout-steps 40 --helmholtz-project --out-dir rollouts/
```
