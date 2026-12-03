# Compiling PyTorch models

OpenAssembler captures a CPU PyTorch `nn.Module` with torch FX at fixed example
shapes, differentiates the captured graph itself, and generates an OA kernel for
every forward, backward, loss and optimizer step. The saved bundle runs on an A100
with only OA-generated SASS. Unsupported operations fail at capture with the
offending FX node and source line; nothing falls back to PyTorch or Triton GPU code.

## Quick start

Any Python file in a repository that defines a module and example inputs works
without configuration:

```python
import torch

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(x)

example_inputs = (torch.randn(17, 8),)
```

Inside the `openassembler` shell:

```text
inspect /path/to/repo --json
cnr /path/to/repo --backend modal --verify
run /path/to/repo --backend modal
```

`--verify` compares outputs (and, for training, gradients and parameters) with a
CPU reference. `run` replays the saved bundle; it never recompiles, so compile
again after editing the model.

## Selecting the model

- **Automatic discovery** reads source ASTs without importing your code. It finds
  `nn.Module` classes (including aliases, local inheritance, package re-exports and
  `src/` layouts) and simple factories, and takes exact FP32 shapes from
  `example_input(s)` or direct calls with `torch.randn/rand/zeros/ones/empty`.
  Literal constructor arguments are kept. It compiles **forward inference with
  synthetic FP32 inputs**; it does not infer your training loop, data or optimizer.
  A successful build saves `output/inferred-openassembler.toml` and
  `output/model-discovery.json` so you can copy and edit the contract.
- **Ambiguity** (several models or shapes, or no shape in the source) needs an
  explicit choice for one command:
  `compile REPO --entrypoint models/net.py:Net --input-shapes '[[128,64]]' --backend modal --verify`.
- **Explicit configuration** in `openassembler.toml` is required for training,
  integer/Boolean inputs, losses, optimizers and the FP16 matrix mode.
  `--frontend model` (alias `torch`) forces the model route; `--frontend native`
  compiles standalone kernel files instead (see [KERNELS.md](KERNELS.md)).

## Configuration

```toml
[model]
entrypoint = "model.py"
factory = "create_model"
input_shapes = [[17, 8]]
mode = "training"
loss = "mse"
optimizer = "sgd"
steps = 3
build_backend = "modal"
```

| Field | Default | Meaning |
|---|---|---|
| `entrypoint` | required | Python file in the repository |
| `factory` | `create_model` | Top-level class or function returning a CPU FP32 `nn.Module` |
| `factory_args`, `factory_kwargs` | empty | JSON-compatible constructor values; `factory_args_json` / `factory_kwargs_json` allow `null` |
| `input_shapes` | required unless discovered | Exact positive shapes, at most 2^28 elements per input |
| `input_dtypes` | `f32` each | `f32`, `i64` or `bool` |
| `input_ranges` | `[0, 1]` each | Half-open integer range used to generate `i64` verification inputs |
| `math` | `fp32` | Or `f16_rne_f32_accum` (FP16-rounded matrix operands, FP32 accumulation) |
| `mode` | `inference` | Or `training` |
| `loss` | `mse` | Or `cross_entropy` |
| `optimizer` | `sgd` | Or `adam`, `adamw`; options below |
| `learning_rate` | 0.01 | Finite, nonnegative |
| `steps` | 3 | Training steps run by verification, 1–1000 |
| `seed` | 7 | Seed for the model and verification inputs |
| `rtol`, `atol` | 1e-4, 1e-5 | CPU-reference tolerances |
| `execution` | `direct` | `cuda_graph` captures whole training steps (rules below) |
| `tensor_packing` | `separate` | `dual` packs both operand layouts once per step (FP16 mode only) |
| `storage_views` | true | Reuse storage for reshapes instead of copying |
| `reuse_storage` | false | Liveness-based buffer reuse across forward and backward |
| `optimizer_fusion` | false | Fuse optimizer updates (not with AMSGrad) |
| `sass_listings` | true | `false` (or `--no-sass`) omits readable SASS |
| `profile_iterations` | 1 | Profile the last N verified iterations |
| `build_backend`, `host`, `gpu`, `budget` | `auto`, –, `A100-40GB`, 900 s | Where and how long to build (budget 30–1800 s per stage) |
| `lr_schedule` | none | `{ name = "constant"/"linear"/"cosine"/"step", warmup_steps, total_steps, min_lr, gamma, step_size }`; applied to the native step and the CPU reference alike (direct execution) |
| `custom_ops` | none | `[[model.custom_ops]]` tables that turn functions or `autograd.Function`s into custom kernel ops without editing the model ([below](#custom-kernels-inside-the-model)) |
| `autograd_functions` | `error` | `differentiate` lets training trace an unregistered custom `autograd.Function` and differentiate its forward (only correct when its backward is the true derivative) |
| `requirements` | none | Extra pip packages for the Modal worker; imports of the model file and its local modules are detected automatically |

Optimizer options: SGD accepts `momentum`, `dampening`, `weight_decay`,
`nesterov`, `maximize`. Adam and AdamW accept `beta1` (0.9), `beta2` (0.999),
`epsilon` (1e-8), `weight_decay` (0 for Adam, 0.01 for AdamW), `amsgrad`,
`maximize`. Parameter groups are not supported.

The Modal worker has CUDA 12.8, Python 3.12, PyTorch 2.7.1, NumPy and einops. Other
third-party packages imported by the model file or its local modules are installed
automatically, pinned as in `requirements.txt`/`pyproject.toml` when they are.

## Supported operations

Every operation has a forward kernel, a derivative for training and a CPU
reference. Shapes are fixed per compiled plan; any positive sizes are accepted
up to 2^28 elements per tensor.

| Family | Coverage |
|---|---|
| Matrix products | `Linear`, `matmul`/`mm` (rank 2–4 with batch broadcasting), `bmm` (equal batches). One register-tiled FP32 GEMM serves every shape. |
| Convolution | `Conv2d`: NCHW, any static stride/padding/dilation, optional bias; implicit GEMM with split-K weight gradients. Grouped and depthwise `Conv2d` run as one dense convolution per group (correct, slow for many groups). `Conv1d` via a height-1 `Conv2d` (`padding="same"` when symmetric) |
| Pooling | `MaxPool2d`, `AvgPool2d` (static kernel/stride/padding; no dilation, `ceil_mode` or returned indices), `AdaptiveAvgPool2d(1)`; deterministic backward |
| Activations | ReLU, ReLU6, sigmoid, SiLU, tanh, GELU (exact or tanh), LeakyReLU, Softplus, Hardtanh, Hardsigmoid, Hardswish, `exp`, `log`, `abs`, `pow` (scalar exponent), `clamp`/`clip` |
| Arithmetic | add, sub, mul, div with broadcasting (rank ≤ 8), neg, square, sqrt, rsqrt, scalar arithmetic, `sin`, `cos` |
| Comparisons and masks | `<`, `<=`, `>`, `>=`, `==`, `!=` (functions and methods), `torch.where`/`Tensor.where`, `masked_fill` (including `-inf`), `~`, `&`, `|`, `logical_not/and/or`, `.float()`, `zeros_like`/`ones_like`/`full_like`; Boolean inputs work as masks |
| Reductions and normalization | Static-axis `sum`/`mean`; last-axis softmax and affine LayerNorm of any width; `RMSNorm`, `GroupNorm`, `InstanceNorm` (input statistics) and `BatchNorm1d/2d` (eval mode with running statistics; training mode with batch statistics, running statistics not updated), modules and functional forms |
| Shape and layout | reshape/view/flatten/unsqueeze/squeeze/`view_as`, expand/`expand_as`/`broadcast_to`, permute/transpose (rank 2–4), `cat`, static chunk/split, basic indexing; eval-mode or `p=0` Dropout |
| Embeddings | `Embedding` with int64 indices (checked on the device); `EmbeddingBag` sum/mean with 1-D int64 indices and offsets, empty bags allowed (checked on the host) |
| Attention | `scaled_dot_product_attention`, FP32 rank 3/4, Boolean broadcast mask or causal, any sequence length, zero dropout |
| Loss | MSE; mean cross-entropy over `[rows, classes]` logits and int64 labels (labels checked on the device) |

Tensors created inside `forward` (`torch.arange(n, dtype=torch.float32)`, fixed
masks) are captured as constants. A custom `torch.autograd.Function` is refused in
training unless it is registered as a custom op (its backward would otherwise be
ignored) or `autograd_functions = "differentiate"` is set.

Not yet supported: dropout with `p > 0` in training (no device RNG), gather/scatter
and advanced indexing, data-dependent control flow, `nn.MultiheadAttention` (use
`F.scaled_dot_product_attention`), grouped-query attention, embedding padding/
max-norm/sparse options, ignored labels/class weights/label smoothing, parameter
groups, and compute dtypes other than FP32 and the FP16 matrix mode.

## Custom kernels inside the model

A function the model calls can be backed by your own kernel (a Python `@kernel`,
CUDA C/C++ or PTX), compiled by OpenAssembler and launched inside the model plan:

```python
from openassembler.ops import custom_op

@custom_op("kernels/act.py:bias_gelu",
           args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
def bias_gelu(x, bias):                      # the PyTorch reference
    return torch.nn.functional.gelu(x + bias, approximate="tanh")
```

- Outside OpenAssembler the call runs the reference. During capture it becomes one
  step; output shapes come from running the reference once on the CPU.
- `block` (default 256), `grid` (default: cover the first output), `args` and `smem`
  are values or functions of the inputs (`args` also receives the outputs). Without
  `args`, kernel parameters named like the reference's parameters take those
  inputs, the remaining pointers take the outputs, and an `n`/`size`/`count` integer
  takes the output's element count.
- Gradients: `backward="derive"` (default) differentiates the reference with native
  kernels (it is recomputed during backward); `backward=<another custom_op>` launches
  your backward kernel, called as `backward(grad, *inputs)` and returning one
  gradient (or `None`) per input; `zero_outputs=True` zeroes outputs first for
  kernels that accumulate with atomics; `backward=None` means inference only.
- `custom_op(...)` also decorates a `torch.autograd.Function` class (pass
  `reference=` when its forward cannot run on the CPU).
- `--verify` compares each custom kernel with its own reference on the exact inputs
  it received, then the whole model as usual; a wrong kernel is named directly.

Without touching the model source, the same can be declared in `openassembler.toml`
(expressions use the reference's parameter names and `out`/`out0`, `out1`, ...):

```toml
[[model.custom_ops]]
replace = "model.py:swiglu"                  # a function or autograd.Function
kernel = "kernels/swiglu.cu:swiglu"
args = ["gate", "up", "out", "gate.numel()"]
# grid, block, smem, zero_outputs, reference, name, backward = "derive"|"none"|<entry name>
```

[`testcases/04_custom_kernels_in_model`](../testcases/04_custom_kernels_in_model/)
uses both forms with Python and CUDA C kernels and trains on an A100.

## Numerics

FP32 storage, accumulation and master weights by default. `f16_rne_f32_accum`
rounds each matrix-product operand to FP16 (round to nearest even) and keeps FP32
accumulation, output and state; the CPU reference applies the same rounding, so
it differs from PyTorch autocast. In this mode the default `separate` packing
needs full-tile GEMM shapes; `tensor_packing = "dual"` pads linear dimensions up
to 512 and reuses both operand layouts per step. FP16 `bmm` supports equal
batches through 32 and dimensions through 512.

Index and label checks are exact: an out-of-range embedding index or class label
produces NaN for that row (never an out-of-bounds read) and the runtime raises
`ValueError` at its next call or `synchronize()`. `EmbeddingBag` indices and
offsets are validated on the host before every launch.

## Execution and performance

- **Direct execution** (default) prepares each kernel launch once and reuses its
  parameter block while tensor addresses stay the same.
- **Automatic CUDA graphs**: each forward, backward and update phase is captured
  as a graph the first time its launch sequence repeats, and later calls replay it,
  patching changed scalars such as the learning rate or Adam bias correction.
  An unchanged forward call replays its graph without re-deriving any launch.
- **`execution = "cuda_graph"`** captures whole training steps (forward, loss,
  backward, update) for fixed input storage. It requires training mode and plain
  SGD without options; cross-entropy and embedding inputs are allowed,
  `EmbeddingBag` models are not. Replaced or externally modified parameters need a
  new preparation.
- **Storage**: `storage_views` removes copy launches for contiguous reshapes;
  `reuse_storage` assigns buffers by exact-size liveness across forward and
  backward (one CUDA stream).

## Python API

```python
from openassembler.modelfront import compile_model, load_model
from openassembler.modelfront.frontend import export_model

compiled = compile_model(cpu_model, (cpu_example,), "model-output").cuda()
prediction = compiled.native_forward(cuda_input)
compiled.native_train_step(cuda_input, cuda_target, learning_rate=0.01)
compiled.close()

restored = load_model("model-output").cuda()      # no compiler, no project import
export_model("model-output", "deployment.zip")      # plan, weights and OA cubins only
```

`compile_model` also accepts `math_mode`, `loss`, `optimizer`,
`optimizer_fusion`, `storage_views`, `reuse_storage`, `tensor_packing` and
`sass_listings`. The returned module also works as a PyTorch autograd function,
but then external PyTorch code may run loss/optimizer kernels; use
`native_forward` / `native_train_step` for OA-only execution.

**Checkpoints.** `Runtime.save_checkpoint(path, application={...})` and
`load_checkpoint(path)` (or `CompiledModel.save_native_checkpoint` /
`load_native_checkpoint`) save every captured parameter and buffer, the full
optimizer state and step, CPU RNG state and your JSON application data at a
completed update. Loading checks program identity and never unpickles.

**KV-cache decoding.** `DecodeSession(prefill_runtime, buckets,
cache_inputs=('past_k', 'past_v'))` runs OA prefill and exact past-length
variants with one-token appends. Unknown lengths reject unless you pass an
explicit `specialization` factory with a maximum context and build budget. The
cache prefix is copied each step; there is no paging or continuous batching.

## Build output

```text
repo/output/
  manifest.json        sources, kernels, ownership and verification state
  cubin/  sass/        OA GPU modules and readable disassembly
  .build/              generated PTX, plan, weights and reports
  runs/  run.json      execution records
```

Keep the whole output directory for `run`; a cubin alone is not enough. Use
`--out-dir` to build elsewhere and pass the same directory to `run`.

## Examples

| Example | Shows |
|---|---|
| `examples/native_model` | Residual MLP, MSE + SGD training |
| `examples/native_cnn` | Conv2d CNN training |
| `examples/native_attention_model` | Attention, LayerNorm, GELU, FP16 matrix mode with graph replay |
| `examples/native_language_model` | Embedding, causal attention, cross-entropy, fused AdamW |
| `examples/native_tensor_model` | FP16 tensor-core linear layers |
| `examples/native_mixed_repo` | A model plus standalone CUDA/PTX/Python kernels in one repository |
| `examples/autodiscovered_model` | Configuration-free discovery |
