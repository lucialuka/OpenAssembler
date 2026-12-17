# OpenAssembler test cases: ML repositories with custom GPU kernels

Ten ML repositories exercising OpenAssembler across standalone custom kernels,
model-integrated `@custom_op`s, zero-config discovery, and complex multi-file architectures.
Follow the engineering playbook in [docs/guides/ML_REPO_GUIDE.md](../docs/guides/ML_REPO_GUIDE.md).

## End-to-end verified fixtures (`01`–`05`)

| Folder | Model | Custom kernels |
|---|---|---|
| [`01_tabular_residual_regressor`](01_tabular_residual_regressor/) | Residual MLP, MSE + SGD momentum | `bias_gelu`, `residual_add_scale`, `sgd_momentum`, `mse_partial`, `sum_partials` |
| [`02_cnn_image_classifier`](02_cnn_image_classifier/) | Small CNN, cross-entropy + AdamW | `depthwise_conv3x3`, `channel_affine_relu`, `global_avg_pool`, `softmax_xent_rows`, `argmax_rows` |
| [`03_tiny_causal_lm`](03_tiny_causal_lm/) | 2-layer decoder LM, next-token cross-entropy + AdamW | `embedding_gather`, `rmsnorm_rows`, `rope_apply`, `causal_softmax_rows`, `swiglu.cu` |
| [`04_custom_kernels_in_model`](04_custom_kernels_in_model/) | MLP calling custom ops in `forward`, MSE + SGD momentum | In model: `rmsnorm_rows` & `softmax_rows` (CUDA C), `bias_gelu` + bwd (Python), `swiglu.cu` (TOML) |
| [`05_layers_and_masks`](05_layers_and_masks/) | Unmodified Conv1d, depthwise Conv2d, GroupNorm, BatchNorm (train), InstanceNorm, RMSNorm, `where`, `masked_fill(-inf)`, `sin`/`cos` | None |

## Complex open-source architecture benchmarks (`06`–`10`)

Audited across discovery, preflight blockers, memory budget guards, and CUDA extension pairing in
[DISCOVERY_HARNESS.md](../docs/guides/DISCOVERY_HARNESS.md#4c-read-only-empirical-audit-across-ml-repositories-0110):

| Folder | Architecture & CUDA extension |
|---|---|
| [`06_hybrid_mamba_moe_lm`](06_hybrid_mamba_moe_lm/) | Hybrid Mamba-2 + GQA + Top-K MoE LM (`kernels/fused_selective_scan.cu`) |
| [`07_bev_fusion_autonomous`](07_bev_fusion_autonomous/) | Multi-modal LiDAR + 6-Camera BEV Fusion (`kernels/bev_pool_v2.cu`) |
| [`08_se3_protein_diffusion`](08_se3_protein_diffusion/) | SE(3)-Equivariant Pairformer + IPA diffusion (`kernels/fused_ipa_attention.cu`) |
| [`09_av_flow_codec`](09_av_flow_codec/) | Audio-Visual Rectified Flow + RVQ neural codec (`kernels/fused_rvq_lookup.cu`) |
| [`10_pino_fluid_surrogate`](10_pino_fluid_surrogate/) | 3D Fourier Neural Operator + MeshGraphNet surrogate (`kernels/fused_spectral_conv3d.cu`) |

## Run verified fixtures (`01`–`05`)

```sh
testcases/run_all.sh                         # all verified fixtures on Modal (needs `modal setup` once)
testcases/run_all.sh 02_cnn_image_classifier # one fixture
testcases/run_all.sh --backend user@a100     # on your own A100 host
```
