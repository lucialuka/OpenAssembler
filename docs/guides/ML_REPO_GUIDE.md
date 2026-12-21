# Compiling and running your ML repository with OpenAssembler

This playbook is for ML scientists and engineers who want to **compile an existing PyTorch repository
(plus optional custom kernels) directly to native NVIDIA A100 (SM80) machine code** with minimal or
zero source edits.

If you prefer an AI coding agent to run preflight and minimal adaptation for you, use
[ML_REPO_AGENT_PROMPT.md](ML_REPO_AGENT_PROMPT.md). For complete schemas and operator contracts,
see [MODELS.md](../reference/MODELS.md), [KERNELS.md](../reference/KERNELS.md), and
[COMMANDS.md](../reference/COMMANDS.md).

**Contents**

1. [How OpenAssembler compiles a repository](#part-1-how-openassembler-compiles-a-repository)
2. [Preflight, compilation progress & assisted discovery](#part-2-preflight-compilation-progress--assisted-discovery)
3. [Model structure, fixed shapes & representative batches](#part-3-model-structure-fixed-shapes--representative-batches)
4. [Overrides without editing code (`init`, `openassembler.toml`, CLI flags)](#part-4-overrides-without-editing-code-init-openassemblertoml-cli-flags)
5. [Writing & wiring custom GPU kernels (`@kernel`, `.cu`, `custom_op`)](#part-5-writing--wiring-custom-gpu-kernels-kernel-cu-custom_op)
6. [Launch specs for standalone kernels (`run --spec`)](#part-6-launch-specs-for-standalone-kernels-run---spec)
7. [Build, verify and run workflow](#part-7-build-verify-and-run-workflow)
8. [What verification proves (and does not prove)](#part-8-what-verification-proves-and-does-not-prove)
9. [Troubleshooting](#part-9-troubleshooting)
10. [Example repositories & quick reference](#part-10-example-repositories--quick-reference)

---

## Part 1: How OpenAssembler compiles a repository

Point OpenAssembler at an unmodified repository first:

```text
inspect my_repo --preflight
compile my_repo --backend modal --verify
run my_repo --backend modal --verify-application
```

OpenAssembler inspects your files statically (without executing training scripts) and handles two
routes together in a single build, saving `my_repo/output/inferred-openassembler.toml` without
modifying your source tree:

```text
your unmodified repository
├── model.py + train.py             ──►  MODEL route (zero-TOML discovery, or openassembler.toml)
│     nn.Module, dataclass/YAML cfg,     1. infers model factory, shapes/dtypes, loss, optimizer,
│     DataLoader / training loop            LR schedule, dropout/inplace/output selectors statically
│                                        2. traces forward once on CPU at fixed shapes (meta FX tracer)
│                                        3. derives backward, loss and optimizer step itself
│                                        4. compiles every op to A100 SASS and checks vs CPU (--verify)
│
├── kernels/*.py  (@kernel)         ┐
├── csrc/*.cu, kernels/*.cu         ├─►  KERNEL route
│     (incl. PyTorch extensions)    │    each __global__ / @kernel / .entry compiles to A100 SASS;
└── kernels/*.ptx                   ┘    PyTorch C++ host blocks are isolated automatically; call via
                                         custom_op in the model or run standalone with --spec
```

There is **no fallback** to Triton, TorchInductor, cuBLAS, or `ptxas`-emitted GPU instructions. Any
unsupported operation fails with an error naming the file and line. Key rules:

1. **Your training script is read, not executed.** Host `train.py` loops and `DataLoader`s are
   inspected statically to infer the contract; OpenAssembler builds its own native GPU step.
2. **All shapes are fixed per build.** Batch size and sequence length are specialized so buffer
   layouts and GEMM tiles are deterministic. Multiple shapes require separate builds.
3. **Custom kernels integrate cleanly.** Register Python `@kernel`, CUDA `.cu` (including PyTorch
   C++ extension files), or `.ptx` kernels via `@custom_op` or `[[model.custom_ops]]` without
   editing your PyTorch forward pass.

---

## Part 2: Preflight, compilation progress & assisted discovery

### Run preflight first (free, no GPU)

```text
inspect my_repo --preflight
inspect my_repo --preflight --json
```

Static preflight analyzes your repository without importing or executing host training loops and
reports ([`COMMANDS.md`](../reference/COMMANDS.md#inspect-static-repository-coverage-and-preflight)):

- Discovered entrypoint/factory, `@dataclass` / `SimpleNamespace` / YAML config bindings, shapes,
  dtypes, loss, optimizer, LR schedule, and output selectors (`output_key`/`output_index`).
- Traps & hints: `ADAM_ZERO_GRAD_BIAS_TRAP`, unregistered `torch.autograd.Function`, `Dropout(p>0)`,
  `inplace=True`, foreign `@triton.jit` / `@cuda.jit` kernels, and auto-isolated PyTorch `.cu`
  extensions (`info`).
- Hard blockers (exit `1`): data-dependent `if` (`.item()`, `.any()`, etc.), `while` loops in
  `forward`, or unsupported ops (`cumsum`, `topk`, `sort`, `grid_sample`, `nn.LSTM`, etc.).
- Local CPU FX preflight (`fx_preflight` when `torch` is installed locally, guarded by
  `OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`, default `150M` parameters).

### Compilation progress

`compile`, `compiler`, and `cnr` stream live stages to `stderr` (`--progress auto|rich|plain|quiet`,
default `auto`) over local, SSH, and Modal workers while keeping `stdout` clean for `--json`. Pipes,
CI, `NO_COLOR`, and `TERM=dumb` automatically fall back to clean ASCII `[✓]` / `[…]` lines. See
[DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md#1-visual-compilation-stage-checklist---progress) for
display modes and the `@@OA_STAGE@@` protocol.

### Assisted model discovery

When static AST discovery cannot infer a complete contract on complex multi-file repositories, pass
`--discovery-assistant` on `compile`, `compiler`, `cnr`, `inspect`, or `init`:

```bash
# Offline ML/RL policy + 3-gate CPU FX verification (zero network calls)
openassembler cnr my_repo --discovery-assistant local --verify --backend modal

# Local Ollama structured-output server (default: nemotron-mini:4b)
openassembler cnr my_repo --discovery-assistant ollama --verify --backend modal

# Hybrid: local policy first, escalate to NVIDIA Nemotron only on abstention/failure
NVIDIA_API_KEY=... openassembler cnr my_repo --discovery-assistant hybrid --verify --backend modal
```

The local pass can follow a model passed to a typed `@torch.inference_mode()` helper.
It specializes the first observed call with fixed dimensions. Check the selected shapes
and `assistance.input_profile` in `model-discovery.json`. For a different length, supply
an example batch. See the [case 08 walkthrough](DISCOVERY_HARNESS.md#discovering-a-fixed-inference-profile).

For `hybrid` and `nemotron`, the compiler sends only a bounded menu of possible input bindings.
The provider ranks IDs, and the compiler checks each selection locally. Missing shape evidence,
unsupported batch records or an excessive parameter count can end discovery before any API call.
Check `inspect --preflight --json` for `model_discovery.scaffolding.forward_interface`.
An `--example-batch` supplies exact shapes and dtypes for positional tensors or an eligible
named tensor record. Variable-length lists and classes without `forward` still need
a supported entrypoint. Explicit CLI flags, `openassembler.toml` keys, and
`--example-batch` archives always take precedence. Use `--model-config FILE.toml`
to reuse a complete inferred contract from outside the checkout. A fixed dataset
can provide a static input profile when a typed inference helper consumes
the synthetic tensor fields and the call sites agree. Run `inspect --preflight`
to see the selected method and the CPU capture result. See
[DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md) for architecture and G55/Ollama/repo-audit metrics.

---

## Part 3: Model structure, fixed shapes & representative batches

### Repository layout & file discovery rules

OpenAssembler scans tracked (and non-ignored) Git files, or walks directories outside Git. It ignores
`.dotfiles`, `output/`, `build/`, `dist/`, `venv`/`.venv`, `node_modules`, `__pycache__`, and symlinks
(remote uploads cap at `256 MiB` / `20,000` files). **Do not put kernels under `build/` or `dist/`.**

- `.py` files need a top-level `@kernel` decorator to be built as standalone kernels.
- `.cuh` files must directly contain `__global__`; `.cu`/`.cpp`/`.cc`/`.cxx`/`.c` qualify directly or
  via bounded local header includes; `.ptx` needs `.entry`.

### Factory, capture & supported idioms

Your model factory or `nn.Module` runs **on CPU in float32** during capture (`prepare = "auto_cpu_fp32"`
auto-casts non-FP32 CPU weights/buffers; `.cuda()` inside factories is rejected). Meta-backed FX
capture (`OAFxTracer`) resolves `x.size()` arithmetic, buffer slicing (`self.bias[:, :, :T, :T]`), and
optional `forward` kwargs (`targets=None`, `attention_mask=None`) automatically. Required third-party
imports are auto-installed on Modal while guarded `try/except ImportError` and GPU-only packages
(`triton`, `numba`, `flash_attn`, etc.) are skipped automatically.

| Works automatically / via flag | Not yet supported (fails with file + line) |
|---|---|
| `Linear`, `matmul` (rank 2–5), `bmm`, static FP32 `torch.einsum` (rank 0–8) | Dynamic shapes or data-dependent `if`/`while` in `forward` |
| `Conv1d`/`Conv2d` (grouped/depthwise), pointwise `Conv3d`, `ConvTranspose1d`/`ConvTranspose2d`, 2D pooling, zero-padded bilinear `grid_sample`, finite real Fourier transforms and two-input complex `einsum` | Spatial or grouped `Conv3d`, `ConvTranspose3d`, complex-valued training interfaces |
| ~20 activations (incl. `inplace=True` with `allow_inplace = true`), `+=`/`-=`/`*=`/`/=` SSA, arithmetic, `sin`/`cos`, `where`, `masked_fill`, and [example-guarded first-axis masks](../reference/MODELS.md#example-guarded-boolean-selection) in inference | General scatter, general Boolean or multi-tensor indexing |
| `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`, `BatchNorm1d/2d/3d` (training running state + eval), `softmax`, `argmax`/`argmin` | Arbitrary mutable buffers beyond BatchNorm & Philox RNG |
| `Embedding`, `EmbeddingBag`, `torch.gather`, `index_select` / `x[..., pos, :]`, fused `Linear` shortlists, `MultiheadAttention`, SDPA (GQA, Boolean/additive masks, short-query decode) | `MHA` `bias_k`/`bias_v`/`add_zero_attn`, general autocast |
| `Dropout` (`dropout = "rng"` Philox RNG), `F.pad`, `tril`/`triu`, `stack`, `repeat`, tuple/dict outputs, MSE, N-D `cross_entropy`, `SGD`/`Adam`/`AdamW`, `lr_schedule`, `clip_grad_norm` | Parameter groups, higher-order autograd, distributed multi-GPU |

Complete operator rules, tensor size bounds ($\le 2^{28}$ elements), and precision semantics live in
[MODELS.md](../reference/MODELS.md#supported-operations).

### Input data and what "training" means here

By default, CLI verification generates synthetic inputs from discovered/configured shapes, dtypes,
and `input_ranges`. To verify with real correlated batches from your data pipeline (tokens, masks,
shortlists, targets), export NumPy `.npz` archives (`input_0`, `input_1`, …, optional `target`) and
pass repeatable `--example-batch FILE.npz` flags:

```python
import numpy as np

np.savez(
    "batch.npz",
    input_0=features.detach().cpu().numpy(),
    input_1=mask.detach().cpu().numpy(),
    target=labels.detach().cpu().numpy(),
)
```

```sh
openassembler compile my_repo --train --loss cross_entropy --example-batch batch.npz --verify
openassembler run my_repo --example-batch batch.npz --verify-application
```

For `forward(self, batch)` with a single matching dataclass, name the arrays
`batch.FIELD`. The compiler follows tensor field reads in `forward` and in
statically bound submodules that receive the record. Use the exact fields reported in
`model_discovery.scaffolding.forward_interface.input_fields`. Fields the model never
reads stay out of the archive. The saved bundle records the field order and checks it
during replay. FP32 inference also accepts contiguous NumPy `complex64` fields.
Here is an archive for a model that reads `batch.values` and `batch.mask`.

```python
np.savez("named.npz", **{"batch.values": values.astype(np.float32), "batch.mask": mask.astype(bool)})
```

Use the same `--example-batch named.npz` flag for compile and run. You can include
`target` for training. The archive supports FP32, int64 and bool tensors.


- The first batch establishes exact fixed shapes and dtypes (`f32`, `i64`, `bool`). Repeat
  `--example-batch` with matching shapes to cycle multiple batches over `steps`.
- For inference with [guarded Boolean indexing and branches](../reference/MODELS.md#example-guarded-boolean-selection),
  replay inputs must keep the observed selection counts and branch choices. The selected values and
  positions can vary.
- For a method with a list of tensors such as `forward(images, points, intrinsics)`,
  set `input_sequences = { points = 2 }` in an explicit model configuration. In this example the
  positional arrays contain the images, the two point clouds, and the intrinsics in that order.
- Batch files are sent to workers per invocation and remain outside the saved deployment bundle.
- For feeding live PyTorch data loaders into longer training loops, use the Python API in
  [MODELS.md](../reference/MODELS.md#python-api).

---

## Part 4: Overrides without editing code (`init`, `openassembler.toml`, CLI flags)

You rarely need a full handwritten TOML:

1. **Zero-TOML builds** save the inferred contract to `output/inferred-openassembler.toml` without
   editing the repo.
2. **Partial `openassembler.toml` files** (e.g., containing only `[[model.custom_ops]]` or
   `[model]\nsteps = 8`) automatically fill missing keys from discovery while preserving your settings.
3. **`openassembler init`** generates a minimal editable `openassembler.toml` (add `--dry-run` to
   preview, or `--scaffold-kernels` to generate `@kernel` starter stubs under `oa_kernels/` for any
   detected Triton/Numba kernels).
4. **One-off CLI overrides** on `compile` / `cnr`: `--entrypoint FILE:FACTORY`, `--input-shapes '[[...]]'`,
   `--train` / `--infer`, `--model-math` (`fp32`, `f16_rne_f32_accum`, `bf16_rne_f32_accum`,
   `tf32x3_f32_accum`), `--loss`, `--optimizer`, `--lr`, `--steps`, `--clip-grad-norm`, `--dropout`,
   `--allow-inplace`, `--prepare`, `--autograd-functions`, `--example-batch`.

Minimal training TOML example:

```toml
[model]
entrypoint = "model.py"
factory = "GPT"
input_shapes = [[4, 16]]
input_dtypes = ["i64"]
input_ranges = [[0, 64]]
mode = "training"
loss = "cross_entropy"
ignore_index = -1
output_index = 0
dropout = "rng"
optimizer = "adamw"
learning_rate = 0.001
lr_schedule = { name = "cosine", min_lr = 0.0001 }
factory_config = { module = "model", class = "GPTConfig", kwargs = { block_size = 16, vocab_size = 64, n_layer = 2, n_head = 4, n_embd = 32, dropout = 0.1, bias = true } }
build_backend = "modal"
```

Keep verification `steps` modest (e.g. `3–8`) and `learning_rate` reasonable so float differences stay
interpretable. For reduced-precision `bf16_rne_f32_accum` and `tf32x3_f32_accum` behavior and all
30+ TOML fields, see [MODELS.md](../reference/MODELS.md#configuration) and
[MODELS.md](../reference/MODELS.md#numerics).

---

## Part 5: Writing & wiring custom GPU kernels (`@kernel`, `.cu`, `custom_op`)

### 5A. Python `@kernel` functions

Write top-level functions decorated with `@kernel` using explicit parameter annotations (`Array(f32|i32|u32|i64|u64|bool|f16|bf16|i8|u8|i16|u16)`,
`Buffer(...)`, and scalar `i32`/`u32`/`i64`/`u64`/`f32`/`bool`). Files are statically AST-compiled,
never imported or executed. Quick CUDA-to-Python mapping:

| CUDA C | OpenAssembler `@kernel` Python |
|---|---|
| `threadIdx.x` / `blockIdx.x` / `blockDim.x` / `gridDim.x` | `tid_x()` / `ctaid_x()` / `ntid_x()` / `nctaid_x()` (`_y`, `_z`) |
| `float*` / `const __half*` | `Array(f32)` / `Array(f16)` (`x[i]` loads as `f32`) |
| `__shared__ float s[256];` / `__syncthreads();` | `s = shared_array(f32, 256)` / `syncthreads()` (never inside thread-dependent `if`) |
| `atomicAdd(&c[b], v)` / `atomicMax` | `atomic_add(c, b, v)` / `atomic_max(c, b, v)` |
| `expf`, `logf`, `tanhf`, `sqrtf`, `rsqrtf`, `sinf`, `cosf`, `erff`, `floorf` | `exp`, `log`, `tanh`, `sqrt`, `rsqrt`, `sin`, `cos`, `erf`, `float(math.floor(x))` |
| `__shfl_down_sync`, `__shfl_xor_sync` | `shfl_down(v, o)`, `shfl_xor(v, o)` (full warp) |
| `__device__ float f(float x)` | `@device` pure scalar helper (`SourceGraph` resolves cross-file local imports) |

Example elementwise kernel + shared-memory reduction (`testcases/01_tabular_residual_regressor/`):

```python
from openassembler.pyfront import Array, @device, f32, i32, kernel, ctaid_x, ntid_x, tid_x, tanh, shared_array, syncthreads

@device
def gelu_tanh(v: f32) -> f32:
    return 0.5 * v * (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)))

@kernel
def bias_gelu(x: Array(f32), bias: Array(f32), out: Array(f32), rows: i32, cols: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        out[i] = gelu_tanh(x[i] + bias[i % cols])

@kernel
def mse_partial(pred: Array(f32), target: Array(f32), partial: Array(f32), n: i32):
    scratch = shared_array(f32, 256)
    t = tid_x()
    i = ctaid_x() * ntid_x() + t
    d = 0.0
    if i < n:
        d = pred[i] - target[i]
    scratch[t] = d * d
    syncthreads()
    for stride in (128, 64, 32, 16, 8, 4, 2, 1):
        if t < stride:
            scratch[t] = scratch[t] + scratch[t + stride]
        syncthreads()  # outside `if` so all threads reach the barrier
    if t == 0:
        partial[ctaid_x()] = scratch[0]
```

Full `@kernel` math/intrinsics/semantics and tolerances live in [KERNELS.md](../reference/KERNELS.md#typed-python-kernels).

### 5B. CUDA C/C++ (`.cu`) and PTX (`.ptx`)

Put device kernels in `.cu`/`.cpp` with `extern "C"` (or `.ptx` with `.entry`). When a `.cu` file is a
PyTorch C++ extension (`<torch/extension.h>`, `AT_DISPATCH_*`, `<<<...>>>`, `PYBIND11_MODULE`),
OpenAssembler's `cppfront` automatically supplies stub headers and masks host-only blocks (`#if 0`
with `#line` preserved) so only `__global__`/`__device__` code compiles. Avoid `double` math, exact
slow `sinf`/`cosf` (use `__sinf` or `--nvcc-flag=-use_fast_math`), and `printf` (guard with
`#ifndef OPENASSEMBLER`). Full subsets live in [KERNELS.md](../reference/KERNELS.md#ptx).

### 5C. Calling your kernels from a PyTorch model (`custom_op` / `[[model.custom_ops]]`)

Bind a Python function, `Class.method`, or `torch.autograd.Function` to an OpenAssembler kernel in
code or TOML (non-OpenAssembler environments fall back cleanly to the PyTorch reference):

```python
try:
    from openassembler.ops import custom_op
except ImportError:
    def custom_op(*args, **kwargs):
        return lambda fn: fn

@custom_op("kernels/act.py:bias_gelu",
           args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
def bias_gelu(x, bias):  # CPU/eager PyTorch reference
    return torch.nn.functional.gelu(x + bias, approximate="tanh")
```

Or without touching model source in `openassembler.toml`:

```toml
[[model.custom_ops]]
replace = "model.py:swiglu"  # function, Class.method, or autograd.Function
kernel = "kernels/swiglu.cu:swiglu"
args = ["gate", "up", "out", "gate.numel()"]
# optional: grid, block, smem, zero_outputs, reference, backward = "derive" | "none" | "<entry>"
```

During `--verify`, OpenAssembler checks each custom kernel against its own reference on exact runtime
inputs first (naming `custom_op/<name>` on mismatch), then checks full model gradients and state.

---

## Part 6: Launch specs for standalone kernels (`run --spec`)

For non-trivial standalone kernels, describe buffers, kernel steps, argument order, and an optional
NumPy `reference` in a JSON launch spec (generate a starter draft with
`openassembler spec REPO --kernel K --set rows=32 cols=128 --with-reference -o launch/k.json`):

```json
{
  "buffers": {
    "x":    {"dtype": "f32", "count": 4096, "init": "random"},
    "bias": {"dtype": "f32", "count": 128,  "init": "random"},
    "out":  {"dtype": "f32", "count": 4096, "init": "zeros"}
  },
  "steps": [
    {"source": "kernels/activations.py", "kernel": "bias_gelu", "grid": 16, "block": 256,
     "args": [{"buf": "x"}, {"buf": "bias"}, {"buf": "out"}, {"i32": 32}, {"i32": 128}]}
  ],
  "compare": ["out"],
  "reference": "reference.py:check",
  "tolerance": {"rtol": 1e-4, "atol": 1e-5},
  "reps": 5
}
```

Full launch spec schema and buffer dtypes live in
[COMMANDS.md](../reference/COMMANDS.md#describe-an-actual-launch-with---spec).

---

## Part 7: Build, verify and run workflow

Pick a backend (`modal` without local GPU, `user@host` for SSH A100, or `local` on Linux A100 —
setup details in [GETTING_STARTED.md](GETTING_STARTED.md)), then run inside `openassembler`:

```text
# 0. Static inspection & dry-run (free, no GPU)
inspect my_repo --preflight
cnr my_repo --verify --dry-run

# 1. Build & verify model + all kernels (writes output/inferred-openassembler.toml)
compile my_repo --backend modal --verify

# 2. Replay verified model and/or standalone kernel spec
run my_repo --backend modal --verify-application
run my_repo --backend modal --spec my_repo/launch/fused_ops.json
```

Shortcut: `cnr my_repo --backend modal --verify` compiles and immediately replays (`--skip-verify-replay`
skips the redundant second-pass replay after build verification). `run` **never recompiles**; re-run
`compile` after editing code. Failures write full diagnostics to `output/compile-error.json`.

---

## Part 8: What verification proves (and does not prove)

| Check | Proves | Does **not** prove |
|---|---|---|
| Model `--verify` | Outputs, gradients, weights, optimizer state, and custom ops match CPU PyTorch on tested batches (`OA SASS` only) | Behavior on unseen shapes/data or long-horizon stability |
| Kernel `compile --verify` | Emulated OA SASS matches the PTX reference interpreter bit-for-bit (or within fast-math ulps) | That your kernel algorithm matches mathematical intent |
| `run --spec` + `reference` | Actual A100 GPU outputs match your NumPy reference within tolerance | Other input shapes/values outside the spec |
| `run --spec` without `reference` | Execution completes cleanly with expected output sizes and timing | Numerical correctness |

---

## Part 9: Troubleshooting

### Kernel errors

| Message | Cause / Fix |
|---|---|
| `warning: ... uses tid_x() but has no @kernel decorator` | Decorate a top-level function with `@kernel` |
| `warning: ... Triton kernel` / `Numba kernel` | Run `openassembler init REPO --scaffold-kernels` and implement math in `oa_kernels/` |
| `parameter 'n' has no type annotation` / `mixed-type operands` | Add explicit type (`n: i32`) and explicit `float(i)` / `int(x)` casts |
| `syncthreads() is reached under thread-dependent control flow` | Move `syncthreads()` outside thread-dependent `if` branches |
| `printf inside a kernel is not supported` / `mul.f64` | Guard `printf` with `#ifndef OPENASSEMBLER`; replace `double` with `float` |
| `run` reports `MISMATCH` or wrong results only on odd sizes | Add bounds check `if i < n:`, verify buffer `count`/arg order/block size |

### Model & verification errors

| Symptom / Message | Cause / Fix |
|---|---|
| `dropout with p>0 in training mode needs a device RNG` | Set `dropout = "rng"` or `"eval"` (`--dropout rng`) |
| `in-place ... is unsupported` | Set `allow_inplace = true` (`--allow-inplace`) |
| `custom torch.autograd.Function X ...` | Register with `custom_op` or set `autograd_functions = "differentiate"` |
| `model factory must create FP32 CPU parameters` / `.cuda()` | Build on CPU, or set `prepare = "auto_cpu_fp32"` |
| `ADAM_ZERO_GRAD_BIAS_TRAP` / parameter checks fail in Adam | Key/pre-norm bias sees ~0 gradient; OA conditions noise-floor elements automatically (`adam_zero_grad_conditioned`). If borderline, use `bias=False`, widen `atol`, or use SGD |
| `output/compile-error.json` reports `custom_op/<name>` mismatch | Check `args` order, `grid`/`block`, or block-size assumptions against the reference |

---

## Part 10: Example repositories & quick reference

Worked examples live in [`testcases/`](../../testcases/) (`01`–`05` verified end-to-end on Modal A100;
`06`–`10` complex multi-file architectures audited in [DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md)) and
five zero-TOML unmodified repositories live in [`compiler_exp/repo_adaptation/corpus/`](../../compiler_exp/repo_adaptation/corpus/).

```text
inspect REPO --preflight [--discovery-assistant local|nemotron|ollama|hybrid]
init REPO [--dry-run] [--discovery-assistant MODE] [--scaffold-kernels]
compile REPO --backend modal --verify [--progress auto|rich|plain|quiet] [--example-batch F.npz]
cnr REPO --backend modal --verify [--skip-verify-replay]
run REPO --backend modal --verify-application | --spec REPO/launch/X.json
spec REPO --kernel K --set n=4096 --with-reference -o REPO/launch/K.json
```

Read next: [MODELS.md](../reference/MODELS.md) · [KERNELS.md](../reference/KERNELS.md) ·
[COMMANDS.md](../reference/COMMANDS.md) · [STATUS.md](../STATUS.md) · [BENCHMARKS.md](../research/BENCHMARKS.md)
