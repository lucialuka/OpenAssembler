# 01 - Tabular residual regressor

Regression on 16 numeric features with a residual MLP (two blocks of LayerNorm → Linear →
tanh-GELU → Linear), trained with MSE and SGD with momentum.

| File | Role |
|---|---|
| `model.py` | the model contract: `create_model()`, supported operations only, fixed shapes |
| `openassembler.toml` | `[model]`: shapes `[[32, 16]]`, `mode = "training"`, `loss = "mse"`, SGD momentum 0.9, 3 verified steps |
| `kernels/activations.py` | `bias_gelu` (uses a `@device` helper `gelu_tanh`), `residual_add_scale` |
| `kernels/optim.py` | `sgd_momentum`: the fused SGD-with-momentum-and-weight-decay update |
| `kernels/reduce.py` | `mse_partial` (shared-memory block reduction, **256 threads per block**), `sum_partials` |
| `launch/fused_ops.json` | a 5-kernel pipeline: activation → residual → optimizer update → loss partials → loss |
| `train.py` | plain PyTorch loop on the CPU, ignored by OpenAssembler |

```text
compile . --backend modal --verify
compile . --frontend native --backend modal --verify --out-dir output/kernels
run . --backend modal --verify-application
run . --out-dir output/kernels --spec launch/fused_ops.json --backend modal
```

Things this example demonstrates: scalar `f32`/`i32` kernel parameters, `@device` helpers, a
reduction that needs `shared_array` and `syncthreads`, and a multi-step launch spec with every
kernel's arguments listed in declaration order. The kernels are **not** called by the model;
the model's own math (`F.gelu(..., approximate="tanh")`, SGD) is compiled by OpenAssembler's
model route, and the kernels are the hand-written equivalents compiled and launched alongside it.
