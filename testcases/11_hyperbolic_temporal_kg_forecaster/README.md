# 11_hyperbolic_temporal_kg_forecaster

Dual-curvature **Lorentzian Hyperbolic GNN + Continuous-Time Neural Hawkes Process + Spectral Temporal Graph Transformer** for multi-relational dynamic event forecasting (supply-chain disruption and geopolitical knowledge graphs).

## Architecture Overview

1. **Lorentzian Hyperbolic Structural Encoder**: Embeds hierarchical entity taxonomies on the upper sheet of the two-sheet hyperboloid $\mathbb{H}_K^d$ with learnable per-relation curvature $K_r < 0$.
2. **Continuous-Time Neural Hawkes Branch**: Tracks asynchronous edge arrivals with decaying excitation states $c(t) = \bar{c} + (c_{k} - \bar{c})\exp(-\delta(t - t_k))$ for each entity-relation neighborhood.
3. **Cross-Manifold Tangent Fusion Bridge**: Maps Lorentzian states to the origin tangent space $T_o\mathbb{H}_K^d$ via fused CUDA logarithmic maps, fuses with Euclidean Hawkes embeddings, and applies spectral Chebyshev temporal attention.
4. **Custom CUDA Kernel (`kernels/lorentz_fused_ops.cu`)**: Fused Minkowski inner product, pairwise Lorentzian geodesic distance, and log-map projection with warp-level shuffle reductions and exact analytical backward pass.

## Quickstart

```bash
# Distributed training (8x H100 / A100 via torchrun)
torchrun --nproc_per_node=8 train.py --config configs/default.yaml

# Streaming incremental link + event-time forecasting
python infer.py --checkpoint checkpoints/best_ckpt.pt --stream data/live_events.jsonl --top_k 10
```
