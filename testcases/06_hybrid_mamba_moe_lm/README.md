# 06_hybrid_mamba_moe_lm

Hybrid **Mamba-2 Selective State-Space + Grouped-Query Attention (GQA) + Sparse Top-K Mixture-of-Experts (MoE)** language model pipeline supporting multi-node FSDP/Expert-Parallel training and continuous-batching hybrid-cache inference.

## Architecture Highlights

- **Interleaved Backbone (3:1 SSM-to-Attention Ratio)**: Three Mamba-2 selective scan blocks followed by one RoPE Grouped-Query Attention layer, each paired with a capacity-factored Top-2 Sparse MoE feed-forward block on alternating layers.
- **Custom CUDA Kernel (`kernels/fused_selective_scan.cu`)**: Warp-level parallel associative scan (`__shfl_up_sync`) over chunked state trajectories with shared-memory state handoff and analytical backward gradient accumulation.
- **Distributed Sharded Data Loader (`data/distributed_shard_loader.py`)**: Memory-mapped binary token shard streamer with rank-aware deterministic shard partitioning, document-boundary sequence packing, and resumable cursor checkpoints.
- **Custom Composite Loss (`losses/moe_auxiliary_losses.py`)**: Cross-entropy with z-loss logit regularization, Sinkhorn-smoothed load-balancing auxiliary loss, and Multi-Token Prediction (MTP) KL distillation.

## Build Custom CUDA Extension

```bash
python setup.py build_ext --inplace
```

## Distributed Training (FSDP + BF16)

```bash
torchrun --nproc_per_node=8 --nnodes=2 train.py \
  --config configs/train_7b_hybrid.yaml \
  --data-dir /mnt/shards/fineweb_bin \
  --output-dir checkpoints/hybrid_7b
```

## Hybrid KV + Recurrent State Inference

```bash
python infer.py \
  --config configs/train_7b_hybrid.yaml \
  --checkpoint checkpoints/hybrid_7b/step_050000.pt \
  --prompts "Explain warp-level associative scan in CUDA:" \
  --max-new-tokens 256 --temperature 0.7 --top-p 0.9
```
