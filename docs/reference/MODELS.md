# Compiling PyTorch models

OpenAssembler captures a CPU PyTorch `nn.Module` with `torch.fx` at fixed example
shapes, differentiates the captured graph itself, and generates an OA kernel for
every forward, backward, loss, and optimizer step. The saved bundle runs on an A100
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
after editing the model. For the step-by-step workflow playbook, see
[ML_REPO_GUIDE.md](../guides/ML_REPO_GUIDE.md).

## Selecting the model

- **Automatic discovery** reads source ASTs without importing or executing your code. It finds
  `nn.Module` classes (including aliases, local inheritance, package re-exports, `src/` layouts,
  and `@dataclass` / `SimpleNamespace` / YAML config constructors) and factories, and inspects
  `example_input(s)`, direct calls, `DataLoader`/`TensorDataset`/custom `Dataset`/dict batches,
  and `train.py` loops to infer exact input shapes, `f32`/`i64`/`bool` dtypes and ranges,
  training mode, loss (`mse` or `cross_entropy` with `ignore_index` / `label_smoothing`),
  optimizer (`sgd`/`adam`/`adamw`), `lr_schedule`, `clip_grad_norm`, `output_key`/`output_index`,
  `dropout`, `allow_inplace`, `prepare`, and `autograd_functions`. Host scripts are never compiled
  or executed; OpenAssembler saves `output/inferred-openassembler.toml` and
  `output/model-discovery.json` without editing the source repository.
- **Meta-backed FX capture (`OAFxTracer`)** tracks concrete shapes and dtypes during CPU capture,
  so `x.size()`, `C // n_head`, buffer slicing (`self.bias[:, :, :T, :T]`), and omitted optional
  `forward` kwargs (`targets=None`, `attention_mask=None`) trace cleanly without hardcoding shape
  constants. Models may return a single tensor, a tuple/list (including `(logits, None)`), or a
  string-keyed dict (`{"logits": ...}`), with `output_index` or `output_key` selecting the training
  loss tensor. Tensors created inside `forward` (`torch.arange`, `torch.ones`, `torch.zeros`,
  `torch.full` in `f32`, `i64`, or `bool`, up to **1,048,576** ($2^{20}$) elements) are captured
  as constants. A custom `torch.autograd.Function` is refused in training unless it is registered
  as a custom op or `autograd_functions = "differentiate"` is set.
- **Assisted discovery (`--discovery-assistant local|nemotron|ollama|hybrid`):** opt-in fallback on
  `compile`, `compiler`, `cnr`, `inspect`, and `init` when deterministic AST discovery cannot
  uniquely infer a contract (`local` offline ML/RL policy, `ollama` local server, `nemotron` ranking of compiler-generated
  input bindings, or `hybrid` local-first escalation). The hosted model can return up to three
  IDs. Contracts stay local and pass static/security, schema, static parameter memory
  (`OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`, default `150000000`), and isolated CPU FX preflight gates or
  fail closed. Explicit CLI overrides, `openassembler.toml` keys, and `--example-batch` archives
  always take precedence. See [DISCOVERY_HARNESS.md](../guides/DISCOVERY_HARNESS.md).
- **Preflight and scaffolding:** `inspect REPO --preflight` checks discovered contracts, traps
  (`ADAM_ZERO_GRAD_BIAS_TRAP`), unregistered `autograd.Function`s, `Dropout(p>0)`, `inplace=True`,
  PyTorch C++ extension `.cu` files, foreign Triton/Numba kernels, hard blockers, and optional
  local CPU FX trace. `init REPO [--backend modal]` writes a minimal editable `openassembler.toml`
  (`--scaffold-kernels` emits `@kernel` starter stubs for Triton/Numba kernels).
- **Overrides without editing files:** pass `--entrypoint`, `--input-shapes`, `--train`/`--infer`,
  `--model-math`, `--loss`, `--optimizer`, `--lr`, `--steps`, `--clip-grad-norm`, `--dropout`,
  `--allow-inplace`, `--prepare`, or `--autograd-functions` on `compile` / `cnr`.
- **Component builds** use `--entrypoint FILE:CLASS` with representative inputs. Discovery can
  recover scalar constructor arguments from direct assignments in a configured parent, including
  repeated layers in a `ModuleList`. A child starts in inference mode with its own output and loss
  settings. `--model-only` additionally skips the separate repository kernel build. The graph
  still requires native operators and all custom kernels it calls. See the
  [verified examples](../guides/DISCOVERY_HARNESS.md#component-builds).
- **Representative inputs:** repeat `--example-batch FILE.npz` on `compile`, `cnr`, or `run` to
  supply positional tensors from your own data pipeline (first archive sets fixed shapes/dtypes).
  See [input data & replay](../guides/ML_REPO_GUIDE.md#input-data-and-what-training-means-here).
- **Partial or explicit `openassembler.toml`:** optional. A partial TOML (e.g. only
  `[[model.custom_ops]]` or `[model]\nsteps = 9`) completes missing fields from discovery without
  overwriting explicit keys; `--frontend model` (alias `torch`) forces the model route while
  `--frontend native` compiles standalone kernels ([KERNELS.md](KERNELS.md)).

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
| `forward_method` | `forward` | Public instance method used for CPU capture and verification. A static, typed inference helper can establish the method. |
| `factory_args`, `factory_kwargs` | empty | JSON-compatible constructor values; `factory_args_json` / `factory_kwargs_json` allow `null` |
| `factory_config` | none | Config object constructor `{ class, kwargs, optional module, optional as_kwarg }` (e.g. `@dataclass` or `types.SimpleNamespace`; passed as positional arg 0 unless `as_kwarg` is set) |
| `input_shapes` | required (unless discovered or supplied in an example batch) | Exact positive shapes, at most $2^{28}$ elements per input |
| `input_fields` | omitted for positional inputs | Sorted runtime tensor fields of one statically matched record argument. Named `batch.FIELD` arrays infer this order. |
| `input_args` | none | Sorted names of trailing positional tensors after the record. The bundle orders these after `input_fields` and the compiler binds them in the original method's parameter order. Use `arg.NAME` arrays in named example batches. |
| `input_sequences` | none | Map positional parameter names to fixed list lengths. For `input_sequences = { points = 2 }`, two consecutive tensors in `input_shapes` and positional example batches bind to the `points` list. Each tensor can have a different shape. |
| `record_constants` | none | Additional record fields fixed by a contract with a pinned entrypoint and known shapes. A field can hold a signed 32-bit integer, a list of 1–256 finite FP32 values, or `{dtype = "i64", values = [...]}` with 1–65,536 int64 values. |
| `input_dtypes` | `f32` each | `f32`, `i64`, `bool`, or `c64` for FP32 inference |
| `input_ranges` | `[0, 1]` each | Half-open range `[lo, hi)` (`-2^31 <= lo < hi <= 2^31`) for synthetic `i64` inputs. `EmbeddingBag` offsets follow the bag's token-count contract. |
| `math` | `fp32` | `f16_rne_f32_accum` and `bf16_rne_f32_accum` round matrix operands and accumulate in FP32. `tf32x3_f32_accum` uses three TF32 products for selected FP32 forward projections. |
| `mode` | `inference` | Or `training` |
| `cpu_device_branches` | `false` | In inference, `true` specializes tensor `.is_cuda` predicates to their CPU reference branch during capture. Use this in a saved model contract when the CPU branch expresses the desired model operation. |
| `loss` | `mse` | Or `cross_entropy` (rank-2+ `[..., classes]` logits) |
| `ignore_index` | none | Integer label index ignored by `cross_entropy` loss and gradient |
| `label_smoothing` | `0.0` | Cross-entropy label smoothing factor in `[0.0, 1.0)` |
| `output_key` / `output_index` | none | Select which tensor entry in a dict or tuple/list model output feeds training loss (at most one) |
| `dropout` | `error` | Training dropout mode: `rng` (stateless Philox-4x32-10 RNG; requires `execution = "direct"`), `eval` (identity), or `error` |
| `allow_inplace` | `false` | `true` lowers `inplace=True` activations (`ReLU`, `SiLU`, `LeakyReLU`, `Hardtanh`, `ReLU6`, `Softplus`, `Tanh`, etc.) and `+=`/`-=`/`*=`/`/=` safely in SSA form |
| `prepare` | `strict` | `auto_cpu_fp32` casts CPU non-FP32 parameters and floating-point buffers to contiguous CPU FP32 before capture (`.cuda()` in factories is still rejected) |
| `optimizer` | `sgd` | Or `adam`, `adamw`; options below |
| `learning_rate` | `0.01` | Finite, nonnegative |
| `clip_grad_norm` | none | Finite positive float for pure-OA global L2 gradient norm clipping (requires training mode and `execution = "direct"`) |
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
| `custom_ops` | none | `[[model.custom_ops]]` tables turning functions, methods, or `autograd.Function`s into custom kernel ops without editing the model ([below](#custom-kernels-inside-the-model)) |
| `autograd_functions` | `error` | `differentiate` lets training trace an unregistered custom `autograd.Function` and differentiate its forward (valid only when backward is the true derivative) |
| `requirements` | none | Extra pip packages for the Modal worker; imports of the model file and local modules are detected automatically |

Optimizer options: SGD accepts `momentum`, `dampening`, `weight_decay`,
`nesterov`, `maximize`. Adam and AdamW accept `beta1` (0.9), `beta2` (0.999),
`epsilon` (1e-8), `weight_decay` (0 for Adam, 0.01 for AdamW), `amsgrad`,
`maximize`. Parameter groups (`param_groups`) and `capturable`/`differentiable`/`foreach`/`fused`/`decoupled_weight_decay` options are rejected.

The Modal worker provides CUDA 12.8, Python 3.12, PyTorch 2.7.1, NumPy, and einops;
other third-party packages imported by the model file or local modules are installed
automatically (pinned from `requirements.txt`/`pyproject.toml` when present), while
optional `try/except ImportError` imports and GPU-only packages (`triton`, `numba`,
`flash_attn`, `bitsandbytes`, `xformers`, `pybind11`) are skipped automatically. On an
SSH host (`--backend user@host`), compatible PyTorch and model packages must already be installed.

## Supported operations

Each supported operation has a native forward implementation and CPU reference. Training plans
also provide gradients for supported differentiable operations. Shapes are fixed per compiled plan,
with a limit of $2^{28}$ elements per tensor.

| Family | Coverage |
|---|---|
| Matrix products & `einsum` | `Linear`, `matmul`/`mm` (rank 2–5 with batch broadcasting), `bmm` (equal batches), and static FP32 `torch.einsum` for tensors of rank zero through eight. Dense FP32 projections select a register tile at capture with aligned vector or unaligned scalar loads. |
| Matrix inverse | `torch.linalg.inv`, `torch.inverse` and `Tensor.inverse` for contiguous FP32 square matrices of size 1–4 in tensors of rank 2–8. Native partial pivoting supports forward and gradients. A zero pivot sets the device status and `Runtime.synchronize()` reports the singularity. |
| Singular value decomposition | `torch.linalg.svd` on finite FP32 or complex64 square matrices of size 2–32 in inference. Supports batch dimensions and both `full_matrices` options for square inputs. The native Jacobi kernel returns descending singular values and checks its left singular basis before returning. |
| Convolution | `Conv1d` and `Conv2d` accept batched or unbatched contiguous FP32 input, static stride and dilation, zero padding, `padding="valid"`, and `padding="same"` at unit stride. Grouped convolution covers all groups in one launch; small depthwise filters use a direct spatial kernel; backward includes tiled dense, split-K weight, and direct depthwise gradients. Pointwise `Conv3d` supports groups=1, unit stride and dilation, no padding and optional bias. |
| Transposed convolution | `ConvTranspose1d`, `ConvTranspose2d`, `F.conv_transpose1d`, and `F.conv_transpose2d` accept batched and unbatched FP32 input, groups, stride, dilation, numeric zero padding, static output padding, and static module `output_size`. Input, weight, and bias gradients are supported. |
| Pooling | `MaxPool2d`, `AvgPool2d` (static kernel/stride/padding; no dilation, `ceil_mode`, or returned indices), `AdaptiveAvgPool2d(1)`; deterministic backward. |
| Activations | ReLU, ReLU6, sigmoid, SiLU, tanh, GELU (exact or tanh), LeakyReLU, Softplus, Hardtanh, Hardsigmoid, Hardswish, `exp`, `log`, `log10`, `log1p`, `sinh`, `cosh`, `acosh`, `abs`, `pow` (scalar exponent or FP32 tensor exponent with a strictly positive constant base), `clamp`/`clip`; `inplace=True` supported when `allow_inplace = true`. |
| Recurrent cells | [PyTorch `GRUCell`](https://docs.pytorch.org/docs/2.7/generated/torch.nn.GRUCell.html) with fixed FP32 vectors or batches, optional biases and hidden input, and gradients through the gate projections. |
| Arithmetic | add, sub, mul, div (and `+=`/`-=`/`*=`/`/=` lowered in SSA form) with broadcasting (rank ≤ 8), neg, square, sqrt, rsqrt, FP32 `floor`, scalar arithmetic, `sin`, `cos`. |
| Normal samples | `torch.randn` in FP32 inference with a fixed shape (rank 0–8) and CPU device during capture. The native kernel draws at runtime with the model seed. |
| Comparisons, casts & masks | `<`, `<=`, `>`, `>=`, `==`, `!=`, `torch.where`/`Tensor.where`, `masked_fill` (including `-inf`), `~`, `&`, `\|`, `logical_not`/`and`/`or`, `.float()`/`.long()`/`.bool()`/`.to()`/`.type_as()` (`f32`/`i64`/`bool` casts), `zeros_like`/`ones_like`/`full_like`, `torch.tril`/`torch.triu` (rank 2–5, static diagonal); Boolean inputs and registered `bool`/`i64` buffers work directly. |
| Reductions & normalization | Static-axis FP32 `sum`/`mean` up to rank 8, `F.normalize` (FP32, p=2, rank 1–4, positive epsilon), full-tensor or one-axis Euclidean `torch.norm`/`Tensor.norm`/`torch.linalg.norm`/`torch.linalg.vector_norm` (FP32 rank 1–4, zero gradient at zero length), last-axis softmax and affine LayerNorm of any width, `RMSNorm`, `GroupNorm`, `InstanceNorm` with input statistics, and `BatchNorm1d/2d/3d` with running state in training and evaluation (module and functional forms). |
| Products | FP32 `torch.cumprod` and `torch.prod` and their tensor methods on a fixed axis. The kernel multiplies in index order, and backward propagates through zero factors by a reverse recurrence. |
| Pairwise distances | `torch.cdist` with p=2 on FP32 rank 2/3 tensors, including a broadcast batch dimension. The default uses matrix multiplication above 25 points in either input. Both explicit compute modes work. Matrix-based distance requires FP32 matrix math. Direct differences have a 2^28 element limit. |
| Integer features | Broadcast int64 addition, subtraction, multiplication, bitwise XOR, and signed comparisons. Int64 `abs`, remainder by a positive constant power of two, `clamp` with two fixed integer bounds, and device-checked `F.one_hot` with a fixed positive class count. `Tensor.int()` can narrow indices before converting them back with `long()`. |
| Index reductions | `torch.argmax`, `torch.argmin`, and tensor methods on contiguous FP32 tensors (full tensor or static axis, `keepdim`), returning int64 indices (ties pick first index; first NaN wins). |
| Index ordering | Finite FP32 or int64 `torch.argsort` and `Tensor.argsort` on a fixed axis of up to $2^{20}$ elements. Ascending and descending order return int64 indices and preserve the original order of ties. [PyTorch argsort contract](https://docs.pytorch.org/docs/stable/generated/torch.argsort.html) |
| Shape, layout & padding | reshape/view/flatten/unsqueeze/squeeze/`view_as`, expand/`expand_as`/`broadcast_to`, permute/transpose (rank 2–5), matrix `t()` and `.T`, `cat`/`concat` (rank 1–5, `f32`/`i64`/`bool`), `torch.stack` (output rank up to 8), `repeat` (rank 1–5), `repeat_interleave`, static chunk/split and FP32 `unbind` (rank 1–5, up to 256 outputs), basic indexing/slicing (incl. `bool`/`i64` tensors/buffers), `F.pad` (constant mode, nonnegative, FP32 rank 1–5); `Dropout` (eval, `p=0`, `dropout = "eval"`, or training `dropout = "rng"` Philox-4x32-10 RNG). |
| Embeddings | `Embedding` with int64 indices (device-checked; supports `torch.arange` positions and registered `i64` buffers); `EmbeddingBag` sum/mean with 1-D int64 indices and offsets, empty bags allowed (host-checked). |
| Gather & index selection | `torch.gather`/`Tensor.gather` and `torch.index_select`/`Tensor.index_select` support `f32`, `i64`, and `bool` with deterministic index-order FP32 backward. Bracket indexing accepts a literal integer list or vector with negative positions, matching constant vectors on adjacent axes, or a constant mask over one complete axis. Includes fused `Linear` shortlists and [example-guarded first-axis masks](#example-guarded-boolean-selection) in inference. |
| Indexed accumulation | FP32 `scatter_add` with int64 indices and a matching contribution shape, including repeated `scatter_add_` calls into fresh zero scratch with `allow_inplace = true`. The kernel accumulates each output in input order and checks the index bounds. Backward gathers the contribution gradients. |
| Indexed accumulation | With `--allow-inplace`, a single positional `index_add_(dim, ids, source)` into fresh FP32 `torch.zeros` allocated in `forward`, or one per distinct fixed leading row of a fresh zero tensor. The index must be a nonnegative 1-D int64 vector. Large leading-axis sums use sorted key ranges while retaining each destination's original addition order. |
| Indexed assignment | With `--allow-inplace`, write each slice along one fixed axis of a fresh FP32 `torch.zeros_like` tensor exactly once before its first read. Up to 256 assignments lower to a stack in index order. Fresh FP32 `torch.zeros` also accepts ordered rectangular tensor writes with fixed integer indices and unit-stride slices. A following scalar assignment fills its selected region. Tensor sources must match the selected slice shape and dtype. |
| Diagonal embedding | `torch.diag_embed` with a fixed integer offset and two fixed axes. FP32 training extracts the diagonal for the input gradient. Complex64 inference embeds both components. |
| Grid sampling | Finite FP32 `F.grid_sample` in bilinear mode with zero or border padding, NCHW or NCDHW input and either `align_corners` setting. Three spatial dimensions use trilinear weights. Border clipping gives zero coordinate gradient at and beyond each edge. |
| Spectral transforms | FP32 `torch.fft.rfftn` and paired complex64 `irfftn`, up to three fixed axes of length 64, with no padding or cropping. [`rfft2`](https://docs.pytorch.org/docs/main/generated/torch.fft.rfft2.html) and `irfft2` use the same lowering and default to the last two axes. Complex64 intermediate values support real and imaginary views, static slices and reshapes, `stack`, matrix products and two-input `einsum` contractions lowered through FP32 kernels. |
| Attention | `nn.MultiheadAttention` (rank 2/3, `batch_first`, self/cross attention, `attn_mask`, `key_padding_mask`, `is_causal`, `need_weights`, `average_attn_weights`, `dropout = "rng"`; excludes `bias_k`/`bias_v`/`add_zero_attn` and simultaneous `attn_mask` + `is_causal`); `F.scaled_dot_product_attention` (FP32 rank 3/4, Boolean or FP32 additive broadcast mask, causal mode, `enable_gqa=True`, `dropout_p` via `dropout = "rng"`, fused short-query decode). |
| Loss | Training only. Inference builds ignore discovered training settings and support multiple outputs. MSE; mean cross-entropy over rank-2+ `[..., classes]` logits (including 3-D `[B, T, V]` directly) and int64 labels (device-checked), with optional `ignore_index` and `label_smoothing` for small and wide (>1024) vocabularies. |

**Currently outside the model operator boundary:** spatial or grouped `Conv3d`,
`ConvTranspose3d`, other FFT and grid-sampling modes, complex-valued training interfaces,
general scatter, general advanced indexing and Boolean masks, data-dependent control flow
(`while` or tensor-value `if`), dynamic shapes
per build, `nn.MultiheadAttention` `bias_k`/`bias_v`/`add_zero_attn`, non-constant `F.pad` modes,
arbitrary mutable buffers beyond BatchNorm running state & RNG, cross-entropy class weights,
parameter groups, and general AMP/autocast.

### Example-guarded Boolean selection

For an inference graph that uses `x[mask]` with a Boolean mask covering complete
leading axes, supply explicit `--example-batch` archives. Every example must
select the same positive number of elements at each occurrence. The compiler observes the
lengths during CPU capture and keeps the masks and selected rows as runtime values.
The device recomputes each count and reports a shape error on synchronization if the
length changes. Several arrays selected by the same mask can share one ordered index
vector.

Scalar Boolean branches such as `if bool(mask.any())` can use the same examples.
All examples must take the same branch at each occurrence. Replay checks the condition
on the device and reports a contract error if it selects a different branch.

### Verifying singular value decomposition

The inference kernel uses 14 fixed Jacobi sweeps and completes an orthonormal
basis for singular values below its relative rank threshold. Verification of a
factorization can compare singular values, reconstruction, and orthogonality.
Individual singular vectors can differ by a sign or phase and can form different
bases for repeated singular values. [PyTorch SVD documentation](https://docs.pytorch.org/docs/2.7/generated/torch.linalg.svd.html)

`nn.TransformerEncoder` and `nn.TransformerEncoderLayer` lower through their
existing attention, feedforward and normalization modules. Both normalization
orders and input layouts are supported. The padding mask path uses dense
tensors. The encoder can use `enable_nested_tensor=False` to select that path.
An A100 check covered per-head attention masks and FP32 additive padding masks.
[PyTorch TransformerEncoder documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.TransformerEncoder.html)

`nn.TransformerDecoder` and `nn.TransformerDecoderLayer` lower self-attention,
cross-attention, feedforward layers, and normalization through the same native
operator families.

Each captured `torch.randn` site receives its own Philox counter stream.
Native forward calls advance the invocation counter. The same bundle, model
seed and invocation order reproduce the samples. This stream belongs to
OpenAssembler. Eager verification supplies its CPU reference samples to the
original model's `torch.randn` calls. Custom generators, training capture and
runtime-dependent sample shapes are outside this interface.

For the finite-size real transforms, the compiler builds Fourier coefficient
matrices and lowers each axis through the native FP32 linear kernels. With
`--allow-inplace`, consecutive static writes into compiler-tracked complex
zero scratch or a fresh clone lower to tensor updates. The compiler checks
that a clone's first read follows its final assignment. This path supports the spectral blocks
in [case 10](../guides/DISCOVERY_HARNESS.md#full-build-with-3d-spectral-layers).

FP32 inference accepts contiguous materialized `complex64` inputs, parameters
and buffers. Each complex value occupies two interleaved FP32 elements, with a
maximum of $2^{27}$ values per tensor. The plan records the logical shape, and
saved weights retain both components. The native runtime operates on the real
and imaginary parts. The PyTorch host binding reconstructs complex outputs in
`native_forward` and in a `torch.no_grad()` forward.

FP32 softmax supports a fixed non-last axis at ranks two through five. The
compiler moves that axis to the end, applies native row softmax, and restores
the original axis order. Backward uses the same layout transforms.

### Einstein summation

`torch.einsum` accepts a static string equation or integer sublists, supporting implicit and explicit
output order, broadcast labels, ellipses (retained or reduced), and repeated labels within an operand
(reading the diagonal and backpropagating only to diagonal positions). Supported inputs have positive
static dimensions and FP32 storage (rank `0–8`).

The compiler reduces axes belonging to only one operand before forming a matrix product and folds
broadcast batch axes into matrix dimensions. In FP32 math mode, batched projections with up to `8`
input and `8` output features (such as `[batch, views, points, in_features]` with `[batch, views, out_features, in_features]`)
can read coefficient rows directly in a fused kernel; training builds gradients with native batched
matrix kernels.

### Shortlists, gather & index selection

- **Checked gather:** For large last-axis gather backward (`>= 32` rows, `>= 8,192` columns, `4..32`
  picks per row), each block keeps only picked indices and values in shared memory and sums duplicates
  in index order. Middle-axis gather backward groups eight contiguous output coordinates per block.
  Cropped/odd shapes fall back to the general deterministic kernel.
- **Compact `index_select` & bracket indexing:** Reads a 1-D `int64` index vector directly; for
  eligible gradients, builds a compact bitmap of active positions and visits matches in ascending order.
- **Shared linear shortlists (`self.project(x)[..., pos]` or `.index_select(-1, pos)`):** When a
  projection feeds only a shared `int64` shortlist (`4..512` picks, `32..512` activation rows,
  `4,096..32,768` classes, `128..1,024` input features), inference skips unrequested classes (and packs
  selected weights once when faster), training keeps gradients compact on the shortlist (including
  tiled packed input gradients for larger shortlists with finite-value guards), and plain-SGD `train_step`
  fuses gradient expansion directly into the parameter update.
- **Per-row selected FP32 projections (`self.project(x).gather(-1, shortlist)`):** When the projection
  has a single consumer (`4..32` picks/row, `32..512` input rows [`128..512` for weight grad],
  `4,096..32,768` classes, `128..512` features), forward fuses projection + checked gather and backward
  skips zero-gradient rows via on-device NaN/Inf/signed-zero checks. See
  [`exp/triton_parity/a100_review/README.md`](../../exp/triton_parity/a100_review/README.md#selected-fp32-projection)
  and [`docs/research/BENCHMARKS.md`](../research/BENCHMARKS.md).

### Fused attention, additive masks & grouped-query decode

- **Short-query FP32 decode fusion:** An inference build can fuse
  `F.scaled_dot_product_attention` when each head has `1..4` query rows (`FP32` rank 3–4, grouped-query
  heads, key widths `8..128` divisible by 8, value widths `<= 128`, up to `32,768` keys, Boolean or
  FP32 additive broadcast masks, custom scale, causal `is_causal=True`, dropout off; fully masked
  rows return zero). Each block keeps tile scores in shared memory and a second pass combines per-tile
  max, `sum(exp)`, and weighted values while reading grouped KV caches directly without expansion.
- **Additive SDPA masks & compact GQA:** SDPA accepts FP32 additive masks (including `-inf` entries
  for excluded positions) with broadcast gradient reduction. On eligible FP32 plans (`32..1,024`
  query/key lengths, `32..128` head width), score computation fuses scaling and skips masked causal
  tiles, keeping single-copy KV heads compact in forward and expanding on demand during backward.

### BatchNorm running state

Training uses the batch mean and biased variance to normalize activations while updating
`running_mean`, unbiased `running_var`, and `num_batches_tracked` on the device (`track_running_stats=True`,
fixed momentum or cumulative `momentum=None`). Native checkpoints include these running buffers. To
compile an evaluation build from trained parameters and running buffers:

```python
state = eager_model.state_dict()
native = compiled_model.native_parameters()
with torch.no_grad():
    for spec in compiled_model.plan["parameters"]:
        if spec["target"] in state:
            state[spec["target"]].copy_(native[spec["name"]].detach().cpu())
eager_model.eval()
```

## Custom kernels inside the model

A function, class method, or `torch.autograd.Function` called by the model can be backed by a
compiled Python `@kernel`, CUDA C/C++, or PTX kernel:

```python
from openassembler.ops import custom_op

@custom_op("kernels/act.py:bias_gelu",
           args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
def bias_gelu(x, bias):  # PyTorch reference
    return torch.nn.functional.gelu(x + bias, approximate="tanh")
```

- Outside OpenAssembler, calls execute the PyTorch reference; during capture, they compile to a native
  kernel launch (output shapes come from running the reference once on CPU).
- `block` (default 256), `grid`, `args`, and `smem` (`<= 166,912` bytes) accept constants or callables.
  When `args` is omitted, parameters match input names, remaining pointers map to outputs, and
  common dimension names (`n`/`numel`/`size`/`count`, `rows`/`m`, `cols`/`hidden`/`k`, `seq_len`) are
  inferred automatically.
- `backward="derive"` (default) differentiates the reference with native kernels (single- and
  multi-output ops); `backward=<op>` binds a custom backward kernel `(grad_out0, ..., *inputs)`;
  `zero_outputs=True` zeroes outputs before atomic accumulation; `backward=None` marks inference-only.
- Without editing model source, declare `[[model.custom_ops]]` in `openassembler.toml`
  (`replace` accepts top-level functions, `torch.autograd.Function`, or `file.py:Class.method`):

```toml
[[model.custom_ops]]
replace = "model.py:swiglu"
kernel = "kernels/swiglu.cu:swiglu"
args = ["gate", "up", "out", "gate.numel()"]
# optional: grid, block, smem, zero_outputs, reference, name, backward = "derive" | "none" | <entry>
```

For a CUDA custom op, `kernel` accepts an exact PTX entry or a unique ordinary C++
function name. This includes functions inside named or anonymous namespaces. If
several compiled entries share a name, the error lists the entries and asks for
an exact symbol. For a selected anonymous-namespace entry, the model bundle
uses a content-derived name for the entry and its generated parameters.

An inference-only kernel can declare extra FP32 writable regions with
`workspaces = ["x.shape", "(x.shape[0],)"]`. The compiler evaluates these shapes
on metadata and allocates 16-byte-aligned regions for `work0`, `work1`, and any
additional workspaces referenced in `args`. Set `backward = "none"` and pass an
explicit `args` list. The reference function continues to return the public output tensors.

See [`testcases/04_custom_kernels_in_model`](../../testcases/04_custom_kernels_in_model/).

## Numerics

- **`fp32` (default):** Full FP32 storage, compute, accumulation, and master optimizer state.
- **`f16_rne_f32_accum`:** Rounds matrix operands to FP16 (round-to-nearest-even) with FP32
  accumulation and master state. Default `separate` packing requires full tiles; `tensor_packing = "dual"`
  pads linear dimensions up to `512` (`bmm` up to 32 equal batches, dim ≤ 512).
- **`bf16_rne_f32_accum`:** Rounds matrix operands of `Linear`, `matmul`, and `bmm` (forward and
  backward) to BF16 while keeping FP32 tensors, accumulators, and optimizer state. Larger products use
  native SM80 Tensor Cores (padded/cropped as needed, using a 32×32 fused transpose-pack kernel on
  large transposed inputs and measured tile schedules); smaller products round operands and run native
  FP32 FMA. Verification matches an independent BF16-operand CPU reference; note that small earlier
  FP32 rounding differences can cross BF16 boundaries in deep chains, so validate end-to-end with
  `--example-batch`.

### Compensated TF32 projections

`tf32x3_f32_accum` is an opt-in mode for eligible large forward `Linear` projections (`>= 512` rows,
`>= 512` output columns, `>= 524,288` output elements, `512..1,536` input features; aligned bias
projections with `out_features > in_features` stay on FP32 fused-bias GEMM). Each operand splits into
a TF32 leading part and a rounded TF32 residual; the Tensor Core kernel evaluates the leading product
plus both cross products, accumulating corrections separately in FP32. Training keeps FP32 gradients
and `--verify` compares against the FP32 model.

```bash
openassembler cnr my_repo --infer --model-math tf32x3_f32_accum --verify
```

**On-device index checking & `EmbeddingBag` bounds:** Out-of-range `gather`, `index_select`, `index_add_`,
`Embedding` indices, and cross-entropy class labels are checked on device before addressing (invalid
float outputs become NaN; invalid integer/Bool outputs become `0`; runtime raises `ValueError` at
next call or `synchronize()`). `EmbeddingBag` indices/offsets still validate on host before launch,
and large backward bags use deterministic token-order tiled accumulation.

## Execution and performance

- **Direct execution** (default) prepares launch parameter blocks once (`4,096`-entry cache) while
  tensor addresses remain unchanged.
- **Automatic per-phase CUDA graphs** capture forward, backward, and update phases and replay them,
  patching scalar arguments (LR, Adam bias correction, Philox RNG step) in-place via
  `cuGraphExecKernelNodeSetParams`.
- **`execution = "cuda_graph"` (`TrainingReplay`)** captures whole training steps for fixed input
  storage; requires training mode, plain SGD without options, no `lr_schedule`, `dropout != "rng"`,
  no `clip_grad_norm`, and no `EmbeddingBag`.
- **Memory & reductions:** `storage_views` eliminates contiguous reshape copies; `reuse_storage`
  assigns scratch buffers by exact-size liveness; FP32 MSE with `>= 16,384` elements uses two-stage
  1,024-element parallel tile reductions (`BENCHMARKS.md` for measured timings).

## Python API

```python
from openassembler.modelfront import compile_model, load_model
from openassembler.modelfront.frontend import export_model

compiled = compile_model(cpu_model, (cpu_example,), "model-output").cuda()
prediction = compiled.native_forward(cuda_input)
compiled.native_train_step(cuda_input, cuda_target, learning_rate=0.01)
compiled.close()

restored = load_model("model-output").cuda()      # no compiler, no project import
export_model("model-output", "deployment.zip")      # plan, weights, and OA cubins only
```

Use `from openassembler.modelfront.autograd import compile_model` when passing `allow_inplace`,
`dropout`, `seed`, `output_key`, `output_index`, `ignore_index`, or `label_smoothing`. Calling the
returned object directly integrates with PyTorch autograd (external PyTorch code may run loss/optimizer);
use `native_forward` / `native_train_step` for OA-only execution.

**Checkpoints & KV-cache decoding:** `save_checkpoint` / `load_checkpoint` persist every parameter,
buffer (`f32`, `i64`, `bool`), optimizer state, Philox RNG step, CPU RNG state, and JSON metadata
with program-identity validation and zero unpickling. `DecodeSession(prefill_runtime, buckets, cache_inputs=('past_k', 'past_v'))`
runs OA prefill and exact past-length decode steps with one-token prefix copies (no paged cache or
continuous batching).

## Build output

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
  inferred-openassembler.toml  auto-discovered or assisted contract
  model-discovery.json         static discovery output & assisted provenance
```

Inference can specialize a scalar `.item()` on immutable model state. The
compiler evaluates a bounded expression of scalar parameters or buffers with
`clamp`, `exp` and `detach`, and records the resulting constants in
`plan.json`. The rule does not apply during training or to runtime inputs.
CPU capture and eager verification report CUDA unavailable so repository
code selects its CPU reference branches.

The native artifact archive accepts up to 1,280 MiB of expanded files. Source and
example-batch archive limits remain 256 MiB. The archive stores raw weight files
without ZIP compression. Modal builds return the artifact ZIP in 8 MiB chunks
and check the total size and SHA-256 before publishing. Subsequent validation
still checks the individual artifact manifest, plan, ledger and weight files.
When recompiling the same source into an existing output directory,
OpenAssembler snapshots byte-checked local weights. The build worker recompiles
and verifies the model normally. It omits a weight from the transfer only when
the freshly generated weight matches the local snapshot's SHA-256. Publication
restores those bytes and validates the complete artifact manifest. The build
report records the saved byte and file counts in `artifact_reuse`.
Weight files retain the existing little-endian FP32, int64 and bool encoding.
With NumPy installed, the serializer writes contiguous typed buffers directly.
A local 64 MiB comparison measured a median 43 ms over three writes versus
384 ms before the change. Bytes and hashes matched. These times exclude
native assembly, GPU verification and transfer.


Keep the full output directory for `run`.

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
