# 08_se3_protein_diffusion

SE(3)-Equivariant **Dual-Track Pairformer + Invariant Point Attention (IPA)** diffusion pipeline for *de novo* protein backbone generation and motif scaffolding on `SE(3)^N`.

## Architecture Highlights

- **Heterogeneous Dual-Track Geometric Trunk**:
  - **Pair Representation Track**: Outer-product mean updates + Triangle Multiplicative Updates capturing geometric triangle-inequality constraints across `N x N` residue pairs.
  - **Equivariant Structure Track**: Iterative Invariant Point Attention (IPA) blocks transforming 3D query/key/value points into local residue rigid frames `(R_i, t_i) in SE(3)` with quaternion frame composition updates.
- **Custom CUDA Kernel (`kernels/fused_ipa_attention.cu`)**: Online-softmax fused Invariant Point Attention kernel computing scalar `QK^T`, pair bias, and 3D squared Euclidean point distances in shared memory without materializing `O(B * H * N * N * P)` intermediates.
- **Distributed Quadratic-Budget Loader (`data/distributed_structure_loader.py`)**: Distributed length-bucketed dynamic batch sampler capping `sum(N_i^2)` per GPU rank so variable-length chains (64–512 residues) train without OOM spikes.
- **Custom Structural Biology Loss (`losses/structure_geometry_loss.py`)**: Clamped Frame-Aligned Point Error (FAPE), SO(3) geodesic rotation score matching, backbone distogram cross-entropy, and steric clash violation penalty.

## Build Custom CUDA Extension

```bash
python setup.py build_ext --inplace
```

## Distributed Training (DDP + Self-Conditioning)

```bash
torchrun --nproc_per_node=8 train.py \
  --config configs/se3_backbone_diff.yaml \
  --lmdb-path /mnt/pdb_frames.lmdb \
  --output-dir checkpoints/se3_protein_v1
```

## Reverse SE(3) Diffusion Sampling & PDB Export

```bash
python infer.py \
  --config configs/se3_backbone_diff.yaml \
  --checkpoint checkpoints/se3_protein_v1/ema_step_100000.pt \
  --lengths 128 192 --num-steps 100 --out-dir samples/
```
