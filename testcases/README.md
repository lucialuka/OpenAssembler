# OpenAssembler test cases: ML repositories with custom GPU kernels

Three small but complete ML repositories, each written to follow the repository rules in
[docs/ML_REPO_GUIDE.md](../docs/ML_REPO_GUIDE.md). Each contains

- a **model** (`model.py` + `openassembler.toml`) that OpenAssembler captures, differentiates and
  compiles for training on an A100, checked against a CPU PyTorch reference;
- **custom GPU kernels** (`kernels/`): top-level `@kernel` Python functions (and, in one case, a
  CUDA C file) that are compiled to A100 SASS and launched with a **launch spec** (`launch/`);
- an ordinary **host script** (`train.py`) that OpenAssembler ignores, as in a real repository.

| Folder | Model | Custom kernels |
|---|---|---|
| [`01_tabular_residual_regressor`](01_tabular_residual_regressor/) | residual MLP, MSE + SGD momentum | `bias_gelu`, `residual_add_scale`, `sgd_momentum`, `mse_partial`, `sum_partials` |
| [`02_cnn_image_classifier`](02_cnn_image_classifier/) | small CNN, cross-entropy + AdamW | `depthwise_conv3x3`, `channel_affine_relu`, `global_avg_pool`, `softmax_xent_rows`, `argmax_rows` |
| [`03_tiny_causal_lm`](03_tiny_causal_lm/) | 2-layer decoder LM, next-token cross-entropy + AdamW | `embedding_gather`, `rmsnorm_rows`, `rope_apply`, `causal_softmax_rows`, `swiglu.cu` |

## Run them

```sh
testcases/run_all.sh                         # all three on Modal (needs `modal setup` once)
testcases/run_all.sh 02_cnn_image_classifier # one of them
testcases/run_all.sh --backend user@a100     # on your own A100 host
```

or, inside the `openassembler` shell, for one repository:

```text
inspect testcases/01_tabular_residual_regressor --json
compile testcases/01_tabular_residual_regressor --backend modal --verify
compile testcases/01_tabular_residual_regressor --frontend native --backend modal --verify --out-dir testcases/01_tabular_residual_regressor/output/kernels
run testcases/01_tabular_residual_regressor --backend modal --verify-application
run testcases/01_tabular_residual_regressor --out-dir testcases/01_tabular_residual_regressor/output/kernels --spec testcases/01_tabular_residual_regressor/launch/fused_ops.json --backend modal
```

## What was observed (A100-SXM4-40GB via Modal)

| Repository | Model verification | Kernels | Kernel pipeline launch |
|---|---|---|---|
| `01_tabular_residual_regressor` | passed, 3 steps, 156 checks | 5 kernels by OpenAssembler, 0 ptxas fallbacks, all bit-exact vs the PTX interpreter | 5 kernels, OK |
| `02_cnn_image_classifier` | passed, 3 steps, 84 checks | 5 / 0 / bit-exact | 5 kernels, OK |
| `03_tiny_causal_lm` | passed, 4 steps, 460 checks | 5 (4 Python + 1 CUDA C) / 0 / bit-exact | 5 kernels, OK |

The numerical correctness of each hand-written kernel was additionally checked on the CPU
against a plain-Python reference, on both OpenAssembler's PTX interpreter and its SASS emulator
(the two agree bit for bit; results are within 1e-5 relative of the reference for exact
operations).

These directories are also meant to be copied: replace `model.py`, the config and the kernels with
your own and keep the layout.
