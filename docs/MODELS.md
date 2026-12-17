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
inspect /path/to/repo --preflight
cnr /path/to/repo --backend modal --verify
run /path/to/repo --backend modal --verify-application
```

`--verify` compares outputs (and, for training, gradients, weights, optimizer state, and custom
ops) with a CPU reference. `run` replays the saved bundle; it never recompiles, so compile again
after editing the model. For an end-to-end repository playbook (including traps, custom kernel
recipes, and troubleshooting), see [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md).

## Selecting the model

- **Automatic discovery** reads source ASTs without importing or executing your code. It finds
  `nn.Module` classes (including aliases, local inheritance, package re-exports, `src/` layouts,
  and `@dataclass` / `SimpleNamespace` config constructors) and factories, and inspects
  `example_input(s)`, direct calls, `DataLoader`/`TensorDataset`/custom `Dataset`/dict batches,
  and `train.py` loops to infer exact input shapes, `f32`/`i64`/`bool` dtypes and ranges,
  training mode, loss (`mse` or `cross_entropy` with `ignore_index` / `label_smoothing`),
  optimizer (`sgd`/`adam`/`adamw`), `lr_schedule`, `clip_grad_norm`, `output_key`/`output_index`,
  `dropout`, `allow_inplace`, `prepare`, and `autograd_functions`. Host scripts are never compiled
  or executed; OpenAssembler builds its own native GPU step from the inferred contract and saves
  `output/inferred-openassembler.toml` and `output/model-discovery.json` without editing the
  source repository.
- **Assisted discovery (`--discovery-assistant local|nemotron|ollama|hybrid`):** opt-in fallback on
  `compile`, `compiler`, `cnr`, `inspect`, and `init` when deterministic AST discovery cannot
  uniquely infer a contract. `local` runs a pure-stdlib offline ML/RL policy (`discovery_policy.json`)
  with zero network calls; `nemotron` runs a bounded 3-round NVIDIA Nemotron CEGIS loop (client-only
  `NVIDIA_API_KEY`, skipped on `--dry-run`); `ollama` queries a local Ollama server (default
  `nemotron-mini:4b`, skipped on `--dry-run`); `hybrid` runs `local` first and escalates to Nemotron
  only on abstention or verification failure (`--dry-run` stays offline). Every candidate is
  restricted to 33 allowlisted `[model]`/`custom_ops` fields—strictly blocking `build_backend`,
  `host`, `gpu`, `budget`, `rtol`, `atol`, path traversal (`..`), symlinks, and missing AST/kernel
  symbols—and must pass Gate 1 (static/security), Gate 2 (config schema), the static parameter
  memory guard (`OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`, default `150000000`), and Gate 3 (isolated CPU
  FX preflight subprocess, with deterministic micro-repair) or **fail closed** by abstaining.
  Explicit CLI overrides, `openassembler.toml` keys, and `--example-batch` inputs always take
  precedence. Successful assisted builds save the exact verified contract to
  `output/inferred-openassembler.toml` and record full provenance (`provider`, `mode`, `model`,
  `harness_version`, `rounds`, `repairs`, `gates`, `confidence`, `elapsed_ms`, `stage_ms`,
  `cache_hit`, `source_files`, `custom_ops_matched`) in `output/model-discovery.json` without
  modifying the repository. Discovery finishes before CPU FX capture and has **zero effect on
  compiled SM80 binaries, `plan.json`, or runtime performance**. See
  [DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md) and
  [assisted model discovery](ML_REPO_GUIDE.md#assisted-model-discovery).
- **Preflight and scaffolding:** `inspect REPO --preflight` checks discovered contracts, traps
  (`ADAM_ZERO_GRAD_BIAS_TRAP`), unregistered `autograd.Function`s, `Dropout(p>0)`, `inplace=True`,
  PyTorch C++ extension `.cu` files, foreign Triton/Numba kernels and hard blockers. When
  local PyTorch is available and the model contract is complete, a separate CPU process
  traces the same factory, inputs and capture settings used by `compile`. A failing trace
  returns an error and names the unsupported node when source information is available.
  `init REPO [--backend modal]` writes a minimal editable `openassembler.toml`.
  Add `--scaffold-kernels` to create starter `@kernel` stubs for Triton/Numba kernels.
- **Overrides without editing files:** pass `--entrypoint`, `--input-shapes`, `--train`/`--infer`,
  `--model-math`, `--loss`, `--optimizer`, `--lr`, `--steps`, `--clip-grad-norm`, `--dropout`, `--allow-inplace`,
  `--prepare`, or `--autograd-functions` on `compile` / `cnr`.
- **Representative inputs:** repeat `--example-batch FILE.npz` on `compile`, `cnr`
  or `run` to use positional tensors from your own data pipeline. Compilation
  derives the input shapes and dtypes from the first archive. See the [export
  and replay example](ML_REPO_GUIDE.md#e-input-data-and-what-training-means-here).
- **Partial or explicit `openassembler.toml`:** optional. A partial TOML (for example only
  `[[model.custom_ops]]` or `[model]\nsteps = 9`) completes missing fields from discovery without
  overwriting explicit keys; a complete TOML naming `entrypoint` and `input_shapes` never injects
  scaffolding. `--frontend model` (alias `torch`) forces the model route; `--frontend native`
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
| `entrypoint` | required (unless discovered) | Python file in the repository, relative to repo root |
| `factory` | `create_model` (or discovered) | Top-level class or function returning a CPU FP32 `nn.Module` |
| `factory_args`, `factory_kwargs` | empty | JSON-compatible constructor values; `factory_args_json` / `factory_kwargs_json` allow `null` |
| `factory_config` | none | Config object constructor `{ class, kwargs, optional module, optional as_kwarg }` (e.g. `@dataclass` or `types.SimpleNamespace`; passed as positional arg 0 unless `as_kwarg` is set) |
| `input_shapes` | required (unless discovered or supplied in an example batch) | Exact positive shapes, at most $2^{28}$ elements per input |
| `input_dtypes` | `f32` each | `f32`, `i64` or `bool` |
| `input_ranges` | `[0, 1]` each | Half-open range `[lo, hi)` (`-2^31 <= lo < hi <= 2^31`) for synthetic `i64` inputs. An `EmbeddingBag` offset input follows the bag's token-count contract. |
| `math` | `fp32` | `f16_rne_f32_accum` and `bf16_rne_f32_accum` round matrix operands and accumulate in FP32. `tf32x3_f32_accum` uses three TF32 products for selected FP32 forward projections. |
| `mode` | `inference` | Or `training` |
| `loss` | `mse` | Or `cross_entropy` (rank-2+ `[..., classes]` logits) |
| `ignore_index` | none | Integer label index ignored by `cross_entropy` loss and gradient |
| `label_smoothing` | `0.0` | Cross-entropy label smoothing factor in `[0.0, 1.0)` |
| `output_key` / `output_index` | none | Select which tensor entry in a dict or tuple/list model output feeds the training loss (at most one) |
| `dropout` | `error` | Training dropout mode: `rng` (stateless Philox-4x32-10 RNG; requires `execution = "direct"`), `eval` (identity), or `error` |
| `allow_inplace` | `false` | `true` lowers `inplace=True` activations (`ReLU`, `SiLU`, `LeakyReLU`, `Hardtanh`, `ReLU6`, `Softplus`, `Tanh`, etc.) safely in SSA form; `+=`/`-=`/`*=`/`/=` also lower in SSA form |
| `prepare` | `strict` | `auto_cpu_fp32` casts CPU non-FP32 parameters and floating-point buffers to contiguous CPU FP32 before capture (`.cuda()` in factories is still rejected) |
| `optimizer` | `sgd` | Or `adam`, `adamw`; options below |
| `learning_rate` | `0.01` | Finite, nonnegative |
| `clip_grad_norm` | none | Finite positive float for pure-OA global L2 gradient norm clipping (matches `torch.nn.utils.clip_grad_norm_`; requires training mode and `execution = "direct"`) |
| `steps` | `3` | Training steps run by verification, 1–1000 |
| `seed` | `7` | Seed for the model and verification inputs |
| `rtol`, `atol` | `1e-4`, `1e-5` | CPU-reference tolerances |
| `execution` | `direct` | `cuda_graph` captures whole training steps (rules below) |
| `tensor_packing` | `separate` | `dual` packs both operand layouts once per step (`f16_rne_f32_accum` mode only; pads linear dims ≤ 512) |
| `storage_views` | `true` | Reuse storage for contiguous reshapes instead of copying |
| `reuse_storage` | `false` | Liveness-based buffer reuse across forward and backward |
| `optimizer_fusion` | `false` | Fuse optimizer updates (not compatible with `amsgrad = true`) |
| `sass_listings` | `true` | `false` (or `--no-sass`) omits readable SASS |
| `profile_iterations` | `1` | Profile the last N verified iterations (`1..steps`) |
| `build_backend`, `host`, `gpu`, `budget` | `auto`, –, `A100-40GB`, `900` s | Where and how long to build (budget 30–1800 s per stage) |
| `lr_schedule` | none | `{ name = "constant"/"linear"/"cosine"/"step", warmup_steps, total_steps, min_lr, gamma, step_size }` (`step_size >= 1` for `"step"`; requires `execution = "direct"`) |
| `custom_ops` | none | `[[model.custom_ops]]` tables that turn functions, methods, or `autograd.Function`s into custom kernel ops without editing the model ([below](#custom-kernels-inside-the-model)) |
| `autograd_functions` | `error` | `differentiate` lets training trace an unregistered custom `autograd.Function` and differentiate its forward (only valid when its backward is the true derivative) |
| `requirements` | none | Extra pip packages for the Modal worker; imports of the model file and its local modules are detected automatically |

Optimizer options: SGD accepts `momentum`, `dampening`, `weight_decay`,
`nesterov`, `maximize`. Adam and AdamW accept `beta1` (0.9), `beta2` (0.999),
`epsilon` (1e-8), `weight_decay` (0 for Adam, 0.01 for AdamW), `amsgrad`,
`maximize`. Parameter groups (`param_groups`) and `capturable`/`differentiable`/`foreach`/`fused`/`decoupled_weight_decay` options are rejected.

The Modal worker provides CUDA 12.8, Python 3.12, PyTorch 2.7.1, NumPy and einops. Other
third-party packages imported by the model file or its local modules are installed
automatically, pinned as in `requirements.txt`/`pyproject.toml` when present.
Optional imports inside `try: ... except ImportError:` blocks and GPU-only packages
(`triton`, `numba`, `flash_attn`, `bitsandbytes`, `xformers`, `pybind11`, etc.) are
skipped automatically. On an SSH host (`--backend user@host`), a compatible PyTorch
installation and the model's packages must already be installed there.

## Supported operations

Each admitted operation has a native forward implementation and a CPU
reference. Training follows the differentiable paths in the graph. Shapes are
fixed per compiled plan, with a limit of $2^{28}$ elements per tensor.

| Family | Coverage |
|---|---|
| Matrix products | `Linear`, `matmul`/`mm` (rank 2–5 with batch broadcasting), `bmm` (equal batches), and static FP32 `torch.einsum` for tensors of rank zero through eight. Dense FP32 projections select a register tile at capture. Eligible layouts use vector loads for aligned pointers and scalar loads for unaligned contiguous views. |
| Convolution | `Conv1d` and `Conv2d` accept batched or unbatched contiguous FP32 input, static stride and dilation, zero padding, `padding="valid"`, and `padding="same"` at unit stride. Grouped convolution covers all groups in one launch. Small depthwise filters use a direct spatial kernel. Backward includes tiled dense gradients, split-K weight gradients, and direct depthwise gradients for selected shapes. |
| Transposed convolution | `ConvTranspose1d`, `ConvTranspose2d`, `F.conv_transpose1d` and `F.conv_transpose2d` accept batched and unbatched FP32 input, groups, stride, dilation, numeric zero padding and static output padding. Modules accept a static `output_size`. Input, weight and bias gradients are available. |
| Pooling | `MaxPool2d`, `AvgPool2d` (static kernel/stride/padding; no dilation, `ceil_mode`, or returned indices), `AdaptiveAvgPool2d(1)`; deterministic backward. |
| Activations | ReLU, ReLU6, sigmoid, SiLU, tanh, GELU (exact or tanh), LeakyReLU, Softplus, Hardtanh, Hardsigmoid, Hardswish, `exp`, `log`, `abs`, `pow` (scalar exponent), `clamp`/`clip`; `inplace=True` supported when `allow_inplace = true`. |
| Arithmetic | add, sub, mul, div (and `+=`/`-=`/`*=`/`/=` lowered in SSA form) with broadcasting (rank ≤ 8), neg, square, sqrt, rsqrt, scalar arithmetic, `sin`, `cos`. |
| Comparisons, casts and masks | `<`, `<=`, `>`, `>=`, `==`, `!=` (functions and methods), `torch.where`/`Tensor.where`, `masked_fill` (including `-inf`), `~`, `&`, `\|`, `logical_not`/`and`/`or`, `.float()`/`.long()`/`.bool()`/`.to()`/`.type_as()` (`f32`/`i64`/`bool` casts), `zeros_like`/`ones_like`/`full_like`, `torch.tril`/`torch.triu` (rank 2–5, static diagonal); Boolean inputs and registered `bool`/`i64` buffers work directly. |
| Reductions and normalization | Static-axis `sum`/`mean`, last-axis softmax and affine LayerNorm of any width, `RMSNorm`, `GroupNorm`, `InstanceNorm` with input statistics, and `BatchNorm1d/2d/3d` with running state in training and evaluation. Module and functional forms are supported. |
| Index reductions | `torch.argmax`, `torch.argmin`, and their tensor methods accept contiguous FP32 tensors. Omit `dim` to reduce the whole tensor, or specify one static axis. `keepdim` preserves reduced dimensions. They return int64 indices and select the first matching position on ties. The index can feed later native operations such as an embedding. |
| Shape, layout and padding | reshape/view/flatten/unsqueeze/squeeze/`view_as`, expand/`expand_as`/`broadcast_to`, permute/transpose/`t` (rank 2–5), `cat`/`concat` (rank 1–5, `f32`/`i64`/`bool`), `torch.stack` (rank 1–5), `repeat` (rank 1–5), `repeat_interleave`, static chunk/split, basic indexing/slicing (incl. `bool`/`i64` tensors and buffers), `F.pad` (constant mode, nonnegative padding, FP32 rank 1–5); `Dropout` (eval, `p=0`, `dropout = "eval"`, or training `dropout = "rng"` using stateless Philox-4x32-10 RNG). |
| Embeddings | `Embedding` with int64 indices (checked on the device; supports `torch.arange` positions and registered `i64` buffers); `EmbeddingBag` sum/mean with 1-D int64 indices and offsets, empty bags allowed (checked on the host). |
| Gather | `torch.gather` and `Tensor.gather` accept FP32, int64 or Boolean source tensors and int64 indices. Both tensors have the same positive rank. The index shape gives the output shape and fits the source on every axis except the selected axis. The axis is a static integer and may be negative. FP32 backward sums repeated indices in index order. |
| Index selection | `torch.index_select`, `Tensor.index_select`, and bracket indexing such as `x[..., positions, :]` accept an int64 vector and an FP32, int64, or Boolean source. The index vector replaces the length of one input axis. Bracket indexing accepts negative indices and allows full slices and an ellipsis around the vector. The explicit `index_select` APIs require nonnegative indices. FP32 backward sums repeated indices in vector order. |
| Attention | `nn.MultiheadAttention` (rank 2/3, `batch_first`, self/cross attention, `attn_mask`, `key_padding_mask`, `is_causal`, `need_weights`, `average_attn_weights`, dropout via `dropout = "rng"`; excludes `bias_k`/`bias_v`/`add_zero_attn` and simultaneous `attn_mask` + `is_causal`); `F.scaled_dot_product_attention` (FP32 rank 3/4, Boolean or FP32 additive broadcast mask, causal mode, `enable_gqa=True` grouped-query attention, `dropout_p` via `dropout = "rng"`). |
| Loss | MSE; mean cross-entropy over rank-2+ `[..., classes]` logits (including 3-D `[B, T, V]` directly) and int64 labels (labels checked on the device), with optional `ignore_index` and `label_smoothing` for both small and wide (>1024) vocabularies. |

Index reductions keep the first equal value, including when `-0.0` and `0.0`
tie. If a NaN reaches a reduction, the first NaN wins. A training graph can
use the selected indices to update an embedding table. Gradients stop at the
index selection. [Index reduction verification and A100 timings](../exp/triton_parity/a100_review/README.md#fp32-index-reductions)

### Einstein summation

`torch.einsum` accepts a static string equation or integer sublists. It
supports implicit and explicit output order, broadcast labels, ellipses
that can be retained or reduced, and repeated labels within an operand.
Repeated labels read the diagonal and backpropagate only to those positions.
Supported inputs have positive static dimensions and FP32 storage. Scalar
operands and outputs use rank zero.
[PyTorch equation and sublist syntax](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html)

The compiler reduces axes that belong to only one operand before forming a
matrix product. It can fold broadcast batch axes into matrix dimensions so a
shared weight stays compact. When more than two operands are provided, it
chooses each pair using the size of the contraction and its result. Operands,
results, and temporary tensors are subject to the native model size limits.

```python
# Points are [batch, views, points, in_features].
# Transforms are [batch, views, out_features, in_features].
projected = torch.einsum("bnkj,bnij->bnki", points, transforms)
```

In FP32 math mode, a batched projection with up to eight input and output
features can read the coefficient rows directly in one kernel. The training
plan builds input and weight gradients with the existing native batched
matrix kernels.

### Fused attention for short queries

An inference build can fuse `torch.nn.functional.scaled_dot_product_attention`
when each head has one to four query rows. The kernel accepts contiguous FP32
rank-three or rank-four tensors, grouped-query heads, key widths from 8 to 128
in multiples of 8, value widths up to 128, and up to 32,768 keys for an
unmasked or explicitly masked cache. It supports broadcast Boolean and FP32
additive masks, custom scale, and causal attention with dropout disabled.
Fully masked rows return zero.
The A100 verification uses finite queries, keys and values. The mask cases
include `-inf` additive entries to exclude positions.

Each block keeps the scores for its section of the cache in shared memory.
For a long cache, a second kernel combines the per-section maximum, sum of
exponentials, and weighted value sum. The forward stores these tile
statistics and reads the grouped keys and values directly from the cache.
Use a training build when you need backward and optimizer execution.

`is_causal=True` follows PyTorch's upper-left mask. With one query row this
admits the first key. A cached decoder that reads all available past tokens
can pass its populated cache directly. A decoder with additional visibility
rules can supply a Boolean or additive mask for those positions. [Decode benchmarks and verification](../exp/triton_parity/a100_review/README.md#fused-short-query-attention)

For large gather gradients with matching non-gather dimensions, the compiler
can keep independent FP32 sums in shared memory. Last-axis gathers can use one
block per row. When there are at least 32 rows, at least 8,192 columns and four
through 32 picks per row, each block zeros its output row and keeps only the
picked indices and values in shared memory. The first pick for each output
position owns the write and adds all matching contributions in index order.
Other axes can group eight contiguous output coordinates in a block and read
contributions in groups of four before adding them in index order. Cropped
shapes use the general kernel. The bundle records the chosen schedule.
[A100 gather measurements](../exp/triton_parity/a100_review/README.md#checked-gather-and-its-dense-gradient)

An index-selection kernel reads the one-dimensional index tensor directly.
For eligible gradients, a separate kernel builds a bitmap of the positions
that selected each source row or column. The gradient reuses these maps
across the other axes and visits matching positions in ascending order.
The shorter-vector path scans the same index vector directly.
[A100 index selection results](../exp/triton_parity/a100_review/README.md#compact-index-selection)

A shared shortlist can also follow a linear projection, for example
`self.project(features)[..., positions]` or
`self.project(features).index_select(-1, positions)`. If the projection only
feeds that selection, the compiler can skip the unselected outputs. Short
lists use a single checked projection. Where packing is faster, native index
selection reads the requested weight and bias rows once, then an FP32 matrix
kernel multiplies the smaller matrix with a tile selected for its shape. The
output keeps the original index order, including repeats.

For eligible training shapes, the compiler also keeps the gradient flowing
into the projection compact. It adds the contributions of repeated picks in
their original order, then uses just those classes to compute the input,
weight, and bias gradients. For larger shortlists, the compiler packs the
input derivative's operands in ascending class order and uses a tiled matrix
product. If the weights contain a nonfinite value or a result needs a signed
zero check, the original reduction can be reconstructed directly from the
compact gradient. The optimizer and callers receive the original full-sized
parameter gradients. On an eligible native `train_step` using plain SGD, the
update kernel expands each terminal parameter gradient and applies SGD in one
pass. Separate `backward` and `update` calls support editing the returned dense
gradients before applying them. The compact path is available
for eligible shared vectors with 4 to 512 picks, 32 to 512 activation rows,
4,096 to 32,768 output classes and 128 to 1,024 input features.
[A100 shared shortlist results](../exp/triton_parity/a100_review/README.md#shared-linear-shortlists)

An eligible FP32 `Linear` followed by a last-axis `gather` compiles as one
selected projection. Write the normal PyTorch pair, such as
`self.project(features).gather(-1, shortlist)`. The compiler can fuse it
when the complete projection has a single consumer and the shortlist is
small enough for the measured kernel policy. Matching leading dimensions
can pass through a contiguous view, so batched token and recommendation
models can use the same path. The fused kernel checks the int64 indices,
evaluates selected rows with FP32 accumulation, and adds the corresponding
bias after each dot product.
[A100 selected projection measurements](../exp/triton_parity/a100_review/README.md#selected-fp32-projection)

For eligible FP32 training shapes, the compiler traces the gradient back to
an uncropped gather derivative, including through a contiguous reshape. The
input gradient visits unique class IDs in ascending order and reads the sum
for each class from the gather gradient. The weight gradient builds a mask
of nonzero gradient rows for each class and visits those rows in ascending
order. It writes a dense weight gradient for the existing optimizer. Bias
gradients keep the original reduction.

On-device scans check the current weights and features for NaN and infinity
on each backward pass. A kernel uses the dense reduction when its scanned
operand contains a nonfinite value. It also uses that reduction when skipping
zero terms could change the sign of an underflowed zero. The selected input
gradient covers 32 through 512 input rows and the selected weight gradient
covers 128 through 512 rows. Both schedules cover 4,096 through 32,768 output
classes, 128 through 512 input features, and four through 32 picks per row.
The model, indices and training command use the ordinary PyTorch interface.
[A100 shortlist gradient measurements](../exp/triton_parity/a100_review/README.md#shortlist-training-on-a100)

### Attention masks and grouped-query attention

SDPA adds an FP32 mask to the scaled scores before softmax. The mask can be
broadcast across batch and head dimensions. Its gradient reduces those
broadcast dimensions back to the original input shape. An example batch can
supply `-inf` in a tensor used directly and exclusively as an SDPA mask.
Softmax produces zero for a row whose mask blocks every key. Boolean masks
continue to select keys with `True` entries.

In eligible FP32 plans, the score kernel reads the original key layout and
applies the SDPA scale when it writes the scores. A causal kernel skips
whole tiles above the causal diagonal. For grouped queries, the score and
value kernels map each query head to its key/value head. The forward pass
keeps one copy of each key and value head. If a derivative needs the expanded
layout, the runtime builds it when backward runs. The compiler records the
schedule for query and key lengths from 32 through 1,024 and query head
widths from 32 through 128. Other supported shapes use the general products.
[A100 attention and model measurements](../exp/triton_parity/a100_review/README.md#compact-fp32-attention)

Capture uses a meta-backed FX tracer (`OAFxTracer`) that tracks concrete shapes and
dtypes during tracing, so `x.size()`, `C // n_head`, buffer slicing (`self.bias[:, :, :T, :T]`),
and omitted optional `forward` kwargs (`targets=None`, `attention_mask=None`) trace
cleanly without hardcoding shape constants. Models may return a single tensor, a tuple/list
(including `(logits, None)`), or a string-keyed dict (`{"logits": ...}`), with `output_index`
or `output_key` selecting the training loss tensor. Tensors created inside `forward`
(`torch.arange`, `torch.ones`, `torch.zeros`, `torch.full` in `f32`, `i64`, or `bool`, up to
**1,048,576** ($2^{20}$) elements) are captured as constants. A custom `torch.autograd.Function`
is refused in training unless it is registered as a custom op (its backward would otherwise be
ignored) or `autograd_functions = "differentiate"` is set.

### BatchNorm running state

Training uses the current batch's mean and biased variance to normalize
activations. Layers with `track_running_stats=True` update the running mean,
unbiased running variance, and `num_batches_tracked` on the device. Both fixed
momentum and `momentum=None` (a cumulative average) are supported. Functional
training calls can supply registered FP32 running mean and variance buffers
with a fixed momentum. A layer with tracking disabled uses batch statistics
in both modes.

The saved plan fixes the training or evaluation mode at compile time. Native
checkpoints include the running buffers and counters. To create an evaluation
build from trained state, copy the saved program's tensors back by their
original PyTorch names, then compile the evaluation graph. For a Python model
compiled with `compile_model`, `native_parameters()` returns the live tensors.

```python
state = eager_model.state_dict()
native = compiled_model.native_parameters()
with torch.no_grad():
    for spec in compiled_model.plan["parameters"]:
        if spec["target"] in state:
            state[spec["target"]].copy_(native[spec["name"]].detach().cpu())
eager_model.eval()
```

Open coverage includes general scatter, indexing with multiple tensor indices,
Boolean mask indexing, and data-dependent control flow
(`while` loops or tensor-value `if`), dynamic shapes per build, `nn.MultiheadAttention`
`bias_k`/`bias_v`/`add_zero_attn`, non-constant `F.pad` modes, arbitrary mutable buffers,
embedding padding/max-norm/sparse options, cross-entropy class weights or
other loss functions, parameter groups, and general mixed-precision storage or autocast.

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
  (≤ 166,912 bytes) are values or functions of the inputs (`args` also receives the
  outputs). Without `args`, kernel parameters named like the reference's parameters
  take those inputs, the remaining pointers take the outputs, and integer dimension
  names (`n`/`numel`/`size`/`count`/`total`/`length`/`num_elements`/`n_elements`/
  `elements`/`num`, `rows`/`m`, `cols`/`hidden`/`k`, `seq_len`) are inferred
  automatically from input/output shapes.
- Gradients: `backward="derive"` (default) differentiates the reference with native
  kernels (recomputed during backward; works for both single- and multi-output ops);
  `backward=<another custom_op>` launches your backward kernel, called as
  `backward(grad_out0, [grad_out1, ...], *inputs)` and returning one gradient (or
  `None`) per input; `zero_outputs=True` zeroes outputs first for kernels that
  accumulate with atomics; `backward=None` means inference only.
- `custom_op(...)` also decorates a `torch.autograd.Function` class (pass
  `reference=` when its forward cannot run on the CPU).
- `--verify` compares each custom kernel with its own reference on the exact inputs
  it received, then the whole model as usual; a wrong kernel is named directly.

Without touching the model source, the same can be declared in `openassembler.toml`
(`replace` accepts a top-level function, a `torch.autograd.Function`, or a class
method such as `model.py:Class.method`; expressions use the reference's parameter
names and `out`/`out0`, `out1`, ...):

```toml
[[model.custom_ops]]
replace = "model.py:swiglu"                  # function, Class.method, or autograd.Function
kernel = "kernels/swiglu.cu:swiglu"
args = ["gate", "up", "out", "gate.numel()"]
# grid, block, smem, zero_outputs, reference, name, backward = "derive"|"none"|<entry name>
```

[`testcases/04_custom_kernels_in_model`](../testcases/04_custom_kernels_in_model/)
uses both forms with Python and CUDA C kernels and trains on an A100.

## Numerics

FP32 storage, accumulation and master weights by default. `f16_rne_f32_accum`
rounds each matrix-product operand to FP16 (round to nearest even) and keeps FP32
accumulation, output and state. The CPU reference applies the same operand
rounding. PyTorch autocast has its own output and per-operation dtype rules.
In the FP16 mode the default `separate` packing
needs full-tile GEMM shapes; `tensor_packing = "dual"` pads linear dimensions up
to 512 and reuses both operand layouts per step. FP16 `bmm` supports equal
batches through 32 and dimensions through 512.

`bf16_rne_f32_accum` applies BF16 round-to-nearest-even to the operands of
`Linear`, matrix multiplication and batched matrix multiplication, including
both backward products. It keeps FP32 input and output tensors, accumulators,
master weights and optimizer state. Larger products use native SM80 Tensor
Cores with zero padding and a crop when needed. Smaller products round the
operands then use native FP32 FMA. Batched products can exceed 32 equal batches
within the graph and CUDA launch limits. Convolution and the rest of the graph
keep their existing FP32 arithmetic.

New BF16 bundles record their kernel policy in the captured plan. Large
transposed operands use a 32×32 shared-memory tile that combines BF16 conversion
and transposition. The policy also uses a measured A100 GEMM schedule for
the padded `512×1024×4096` shape. Existing BF16 bundles keep their original
kernel selections when loaded. Recompile to use the faster kernels.

```bash
openassembler cnr my_repo --infer --model-math bf16_rne_f32_accum --verify
```

You can also set `math = "bf16_rne_f32_accum"` in `[model]` or pass it as
`math_mode` to `compile_model`. Verification uses an independent CPU reference
with the same matrix operand precision. Small differences in earlier FP32
arithmetic can cross a BF16 rounding boundary and grow in later layers. Use
representative inputs and choose verification tolerances according to your
model's accuracy requirements. [A100 comparisons and numerical checks](../exp/triton_parity/a100_review/README.md#bf16-model-matrix-operands)

### Compensated TF32 projections

`tf32x3_f32_accum` is an opt-in mode for eligible forward linear projections.
Each operand is represented by a TF32 leading part and a rounded TF32
residual. The Tensor Core kernel computes the leading product and the two
cross products. It accumulates the correction separately in FP32 before
adding it to the leading product. Activations, parameters and outputs use
FP32 storage. Training computes the input and weight gradients with the
original FP32 operands and FP32 matrix products.

The compiler uses this schedule for selected large projections. Its shape
rule requires at least 512 rows, 512 output columns, and 524,288 output
elements, with 512 through 1,536 input features. It pads incomplete tiles and
crops the output. Aligned projections with bias and more output columns than
input features use the FP32 kernel, which adds the bias in the output store.
Other unsupported shapes and operations also use the ordinary FP32 kernels.
Verification compares predictions and gradients with the FP32 model. Use
representative inputs and tolerances that match your accuracy requirements.

```bash
openassembler cnr my_repo --infer --model-math tf32x3_f32_accum --verify
```

You can also set `math = "tf32x3_f32_accum"` in `[model]` or pass it as
`math_mode` to `compile_model`.

[A100 projection and full-model results](../exp/triton_parity/a100_review/README.md#compensated-tf32-projections)

For dense `EmbeddingBag` in sum or mean mode, large gradient shapes use a
tiled kernel selected from the shapes captured in the plan. It preserves
the order of FP32 additions for duplicate indices. CLI verification and replay
generate an int64 token tensor within the embedding range and sorted bag offsets
from the saved plan. The forward pass still validates these values on the host,
so its wall time includes synchronization. Rebuild existing bundles to adopt changed
kernel source contracts, including the FP32 GEMM final-tile fix.

Out-of-range gather, index-selection and embedding indices and class labels are checked on the
device before using them as addresses. Invalid floating-point results become
NaN. Invalid integer and Boolean indexing results become zero. The runtime
raises `ValueError` at its next call or `synchronize()`. `EmbeddingBag`
indices and offsets are validated on the host before every launch.

## Execution and performance

- **Direct execution** (default) prepares each kernel launch once and reuses its
  parameter block while tensor addresses stay the same.
- **Automatic per-phase CUDA graphs**: each forward, backward and update phase is captured
  as a graph the first time its launch sequence repeats, and later calls replay it,
  patching changed scalars such as the learning rate, Adam bias correction, or Philox RNG step
  in-place via `cuGraphExecKernelNodeSetParams`. An unchanged forward call replays its graph
  without re-deriving any launch.
- **`execution = "cuda_graph"`** captures whole training steps (forward, loss,
  backward, update) for fixed input storage via `TrainingReplay`. It requires training
  mode, plain SGD without options, no `lr_schedule`, `dropout != "rng"`, no
  `clip_grad_norm`, and no `EmbeddingBag` (`EmbeddingBag` is rejected at runtime);
  cross-entropy and `Embedding` inputs are allowed. Replaced or externally modified
  parameters need a new preparation.
- **Storage**: `storage_views` removes copy launches for contiguous reshapes;
  `reuse_storage` assigns buffers by exact-size liveness across forward and
  backward (one CUDA stream).

For native FP32 MSE training with at least 16,384 output values, OpenAssembler
sums consecutive 1,024-element tiles in parallel and applies the mean scale
in a second reduction. The bundle records the schedule. Aligned tensors use
vector loads, and contiguous tensors with shifted storage use the same FP32
arithmetic with scalar loads. This fixed reduction order can round the loss
differently from the single-block schedule used for smaller outputs.
[A100 MSE measurements](../exp/triton_parity/a100_review/README.md#tiled-mean-squared-error)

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

`openassembler.modelfront.compile_model` exposes `opt_level`, `math_mode`,
`storage_views`, `reuse_storage`, `sass_listings`, `tensor_packing`, `loss`,
`optimizer`, and `optimizer_fusion`. When you also need `allow_inplace`, `dropout`,
`seed`, `output_key`, `output_index`, `ignore_index`, or `label_smoothing`, call
`from openassembler.modelfront.autograd import compile_model`. The returned module
also works as a PyTorch autograd function, but external PyTorch code may then run
loss/optimizer kernels; use `native_forward` / `native_train_step` for OA-only
execution.

**Checkpoints.** `Runtime.save_checkpoint(path, application={...})` and
`load_checkpoint(path)` (or `CompiledModel.save_native_checkpoint` /
`load_native_checkpoint`) save every captured parameter and buffer (`f32`,
`i64`, and `bool`), the full optimizer state and step, Philox dropout RNG step,
CPU RNG state and your JSON application data at a completed update. Loading
checks program identity and never unpickles.

**KV-cache decoding.** `DecodeSession(prefill_runtime, buckets,
cache_inputs=('past_k', 'past_v'))` runs OA prefill and exact past-length
variants with one-token appends. Unknown lengths reject unless you pass an
explicit `specialization` factory with a maximum context and build budget. The
cache prefix is copied each step; there is no paging or continuous batching.

## Build output

Model builds write a self-contained bundle under `repo/output/` (plus
`repository-native/` when standalone kernels are also present):

```text
repo/output/
  model.json                   model entrypoint & build metadata
  plan.json                    captured forward/backward/optimizer graph plan
  native-ledger.json           kernel provenance & ownership records
  weights.json  weights/       initial parameters and registered buffers
  sources/native.ptx           lowered PTX sources
  native/cubin/  native/sass/  scalar OA cubins and readable disassembly
  native_tensor/               FP16 or BF16 matrix cubin trees (if enabled)
  native_custom/               compiled custom_op cubins (if registered)
  model-artifacts.json         publication byte manifest
  model-build-report.json      verification & build summary
  model-cache-result.json      bundle cache status
  model-run.json               replay metrics (written by `run` / `cnr`)
  inferred-openassembler.toml  auto-discovered or assisted contract (zero-TOML / assisted builds)
  model-discovery.json         static discovery output and assisted-discovery provenance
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
