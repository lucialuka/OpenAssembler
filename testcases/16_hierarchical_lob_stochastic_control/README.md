# 16_hierarchical_lob_stochastic_control

Heterogeneous **Multi-Scale L3 Limit Order Book Causal Conv + Cross-Level Queue Attention + Rough-Volatility Neural SDE + Hamilton-Jacobi-Bellman (HJB) Optimal Execution Controller** for microsecond quantitative trading execution.

## Architecture Highlights

- **L3 Tick-Arrival Branch**: Multi-horizon dilated causal convolution fused with a custom **CUDA C++** warp-level segmented Hawkes intensity prefix-scan kernel (`kernels/lob_event_scan.cu`).
- **Cross-Level Order-Book Attention**: Models dynamic liquidity imbalances across 20 bid/ask queue levels.
- **Rough-Volatility Neural SDE Simulator**: Evolves latent mid-price volatility and market impact trajectories via a custom **Triton** Milstein-scheme SDE stepper (`kernels/sde_milstein_triton.py`).
- **HJB Stochastic Control Policy**: Outputs optimal child-order slice rates and limit/market mix minimizing implementation shortfall and tail CVaR.

## Quickstart

```bash
torchrun --nproc_per_node=8 train.py --config configs/default.yaml
python infer.py --checkpoint checkpoints/lob_exec_best.pt --target_shares 50000 --horizon_steps 64
```
