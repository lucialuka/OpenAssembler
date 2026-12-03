# OpenAssembler test cases: ML repositories with custom GPU kernels

Five small but complete ML repositories, written to follow the repository rules in
[docs/ML_REPO_GUIDE.md](../docs/ML_REPO_GUIDE.md). The first three contain

- a **model** (`model.py` + `openassembler.toml`) that OpenAssembler captures, differentiates and
  compiles for training on an A100, checked against a CPU PyTorch reference;
- **custom GPU kernels** (`kernels/`): top-level `@kernel` Python functions (and, in one case, a
  CUDA C file) that are compiled to A100 SASS and launched with a **launch spec** (`launch/`);
- an ordinary **host script** (`train.py`) that OpenAssembler ignores, as in a real repository.

`04_custom_kernels_in_model` calls its kernels **from the model** (`custom_op` and a
`[[model.custom_ops]]` entry), and `05_layers_and_masks` is a model used without any change for
OpenAssembler (norm layers, Conv1d, depthwise convolution, masks, `where`, `sin`/`cos`).

| Folder | Model | Custom kernels |
|---|---|---|
| [`01_tabular_residual_regressor`](01_tabular_residual_regressor/) | residual MLP, MSE + SGD momentum | `bias_gelu`, `residual_add_scale`, `sgd_momentum`, `mse_partial`, `sum_partials` |
| [`02_cnn_image_classifier`](02_cnn_image_classifier/) | small CNN, cross-entropy + AdamW | `depthwise_conv3x3`, `channel_affine_relu`, `global_avg_pool`, `softmax_xent_rows`, `argmax_rows` |
| [`03_tiny_causal_lm`](03_tiny_causal_lm/) | 2-layer decoder LM, next-token cross-entropy + AdamW | `embedding_gather`, `rmsnorm_rows`, `rope_apply`, `causal_softmax_rows`, `swiglu.cu` |
| [`04_custom_kernels_in_model`](04_custom_kernels_in_model/) | MLP whose `forward` calls custom kernels, MSE + SGD momentum | in the model: `rmsnorm_rows` and `softmax_rows` (CUDA C), `bias_gelu` + `bias_gelu_backward` (Python), `swiglu.cu` (via the toml); standalone `softmax_rows` spec with a NumPy reference |
| [`05_layers_and_masks`](05_layers_and_masks/) | Conv1d, depthwise Conv2d, GroupNorm, BatchNorm (training), InstanceNorm, RMSNorm, `where`, `masked_fill(-inf)`, `sin`/`cos`; MSE + SGD momentum | none |

## Run them

```sh
testcases/run_all.sh                         # all of them on Modal (needs `modal setup` once)
testcases/run_all.sh 02_cnn_image_classifier # one of them
testcases/run_all.sh --backend user@a100     # on your own A100 host
```

or, inside the `openassembler` shell, for one repository:

```text
inspect testcases/01_tabular_residual_regressor
compile testcases/01_tabular_residual_regressor --verify
run testcases/01_tabular_residual_regressor --verify-application
run testcases/01_tabular_residual_regressor --spec testcases/01_tabular_residual_regressor/launch/fused_ops.json
```

## What was observed (A100-SXM4-40GB via Modal)

| Repository | Model verification | Kernels | Kernel pipeline launch |
|---|---|---|---|
| `01_tabular_residual_regressor` | passed, 3 steps, 156 checks (cosine LR schedule) | 5 kernels by OpenAssembler, 0 ptxas fallbacks, all match the PTX interpreter | 5 kernels, OK, matches the NumPy reference |
| `02_cnn_image_classifier` | passed, 3 steps, 84 checks | 5 / 0 / bit-exact | 5 kernels, OK |
| `03_tiny_causal_lm` | passed, 4 steps, 460 checks | 5 (4 Python + 1 CUDA C) / 0 / bit-exact | 5 kernels, OK |
| `04_custom_kernels_in_model` | passed, 3 steps, 106 checks (each custom kernel also against its reference) | 6 / 0 / match | `softmax_rows`, matches the NumPy reference |
| `05_layers_and_masks` | passed, 3 steps, 147 checks | – | – |

The numerical correctness of each hand-written kernel was additionally checked on the CPU
against a plain-Python reference, on both OpenAssembler's PTX interpreter and its SASS emulator
(the two agree bit for bit; results are within 1e-5 relative of the reference for exact
operations).

These directories are also meant to be copied: replace `model.py`, the config and the kernels with
your own and keep the layout.
