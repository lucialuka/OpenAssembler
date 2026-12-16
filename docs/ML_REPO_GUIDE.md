# Compiling and running your ML repository with OpenAssembler

This guide is for engineers who have an ML repository (a PyTorch model, a training script, and
optionally hand-written GPU kernels) and want OpenAssembler to **compile it to A100 machine code
and run it** with as little adaptation as possible.

In many cases you do **not** need to edit your model or write an `openassembler.toml` first. Point
OpenAssembler at your unmodified repository:

```text
inspect my_repo --preflight
compile my_repo --backend modal --verify
run my_repo --backend modal --verify-application
```

On a successful zero-config build, OpenAssembler saves the exact inferred contract to
`my_repo/output/inferred-openassembler.toml` without modifying your source tree. You only need
`openassembler init`, CLI flags, a partial/full `openassembler.toml`, or small source edits when
discovery cannot infer something, you want to override settings, or you want to wire custom kernels
into the model.

If you would rather have an AI coding agent inspect and adapt your repository when needed, give it
[ML_REPO_AGENT_PROMPT.md](ML_REPO_AGENT_PROMPT.md). It is built on this guide.

Five complete example repositories live in [`testcases/`](../testcases/), and five unmodified
zero-config repositories (tiny GPT, ResNet, MHA+GQA transformer, HuggingFace-style LM, and a
PyTorch C++ CUDA extension repo) live in
[`compiler_exp/repo_adaptation/corpus/`](../compiler_exp/repo_adaptation/corpus/).

### Compilation progress

`compile`, `compiler`, and `cnr` display a live stage checklist (`--progress auto|rich|plain|quiet`,
default `auto`) written strictly to `stderr` so `stdout` remains clean for `--json` and scripted
output. Stages span the entire pipeline—repository scan, configuration/batches, static and optional
assisted discovery, contract validation, source packing, worker startup, CPU model construction,
input shape/dtype identification, FX capture and gradient derivation, storage/kernel planning,
native SM80 kernel assembly, repository kernel compilation, optional A100 vs. CPU verification,
and bundle publication. Build workers emit structured `@@OA_STAGE@@` JSON events streamed live over
**local**, **SSH**, and **Modal** transports (post-build timings are also saved in
`model-build-report.json`).

On a color-capable TTY (`--progress auto` or `rich`), OpenAssembler renders a compact header box,
animated Braille spinner (`⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏`), stage status badges (`✓` done, spinner running, `○`
pending, `─` skipped, `⚠` warning, `✗` failed), right-aligned elapsed times, `└─` live sub-details
(for example `connecting to nemotron…` / `round 1/3`, `identifying dtypes` / `[[4, 16]] i64`,
`cache miss · 28 kernel(s)`, `156/156 check(s) passed`), and a live progress bar:

```text
╭─ OpenAssembler · Model Compile ────────────────────────────────────────────╮
│ my_repo · modal · A100-40GB                                                │
╰────────────────────────────────────────────────────────────────────────────╯
  ✓ Scanning repository                                                 0.02s
    └─ model frontend · 6 file(s)
  ✓ Reading model configuration & batches                               0.01s
    └─ auto-discovery
  ✓ Discovering model contract                                          0.01s
    └─ needs assisted discovery
  ✓ Assisted model discovery (hybrid)                                   2.35s
    └─ local_ml · 1 round(s) · conf=0.94
  ✓ Validating shapes & numerical policy                                0.01s
    └─ model.py:create_model · [[4, 16]] i64 · training · cross_entropy · adamw
  ✓ Collecting & packing repository sources                             0.03s
  ✓ Starting modal model build worker                                   4.12s
  ✓ Constructing model on CPU                                           0.48s
  ✓ Identifying & preparing typed input tensors                         0.09s
    └─ [[4, 16]] i64
  ⠋ Assembling native SM80 A100 kernels                                  3.4s
    └─ compiling 28 native SM80 kernel(s)
  ○ Verifying A100 execution vs CPU reference
  ○ Packaging model bundle & build report
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━──────────────────   75%  10.5s
```

When `stderr` is piped/non-TTY, `NO_COLOR` is set, `TERM=dumb`, or `--progress plain` is passed,
the checklist degrades automatically to sequential plain-text lines (`[…]`, `[✓]`, `[-]`, `[!]`,
`[✗]` with indented `└─` details) containing zero ANSI escape sequences or carriage returns. Pass
`--progress quiet` to suppress stage output entirely.

### Assisted model discovery

Try the usual zero-TOML `compile` / `cnr` command first. Simple repos such as
`testcases/01_tabular_residual_regressor` build without a TOML file because static AST discovery
directly finds the factory, `[32, 16]` FP32 input, MSE loss, and SGD (keep its shipped TOML if you
want its cosine LR schedule).

However, **deterministic static AST discovery alone fails on complex custom repositories** (for
example `testcases/02..05` without `openassembler.toml`, external YAML/JSON configs, multi-model
registries, factories placed past byte 6,000 in long files, multi-input `f32`/`i64`/`bool`
signatures, custom `.cu`/`@kernel` ops, tuple/dict outputs, `autograd.Function`, or FP64 CPU
initializations), recovering only **1/17 (5.9%)** of solvable held-out repos. Conversely, **raw
single-shot LLM discovery is unsafe**: a 6 KB file prefix truncates bottom-of-file factories, a
7-field legacy schema drops `input_dtypes`/`input_ranges`/training/ergonomics/`custom_ops`, raw
JSON parsing breaks on `<think>` reasoning tags or markdown fences, and skipping FX verification
admits invalid contracts—producing **12/21 (57.1%) incorrect proposals** in the 21-repo simulated
ablation.

OpenAssembler replaces raw single-shot prompting with a **Compiler-Grounded Discovery Harness**
(`discovery_context.py`, `discovery_policy.py`, `discovery_harness.py`) featuring:

- **AST Repo Map & Head/Tail/Symbol-Span Slicing:** Pure stdlib static analysis (zero user code
  execution; skips `.env`, keys/certs, checkpoints, datasets, symlinks, and outside-repo paths)
  extracts constants (with tuple unpacking and cross-file propagation), `nn.Module`s, factories and
  registries, dataclasses, YAML/JSON/TOML configs, training signals, and custom kernel matches,
  slicing up to 12 Python files (10 KB/file) around `nn.Module`/factory/dataclass/`example_inputs`
  spans.
- **Full Allowlisted Schema & Resilient Parser:** Covers 33 allowlisted `[model]` and `custom_ops`
  fields while strictly forbidding `build_backend`, `host`, `gpu`, `budget`, `rtol`, `atol`, or
  paths outside the repo; strips `<think>` tags and markdown fences before balanced JSON parsing.
- **3-Gate Verification Pipeline:**
  1. *Gate 1 (Static / Security):* strict field allowlist, repo-root path containment (no `..` or
     symlinks), AST symbol and kernel (`@kernel`, `__global__ void`, `.entry`) checks, CLI hint
     consistency.
  2. *Gate 2 (Config Schema):* full `[model]` bounds ($\le 2^{28}$ elements), `f32`/`i64`/`bool`
     dtypes, half-open `i64` ranges, optimizer/schedule rules, mutually exclusive
     `output_key`/`output_index`, and `custom_ops` validation.
  3. *Gate 3 (Isolated CPU FX Preflight):* runs `openassembler.modelfront.worker`
     `action="preflight"` (`check_training=True` for training) in a fresh isolated Python
     subprocess (using CPU eager forward + static `.cu` `__global__` checks when local `nvcc` is
     absent for `.cu` custom ops).
- **Deterministic Micro-Repair & Bounded 3-Round CEGIS:** Deterministically repairs
  compiler-diagnosed `allow_inplace`, `dropout`, `autograd_functions`, `prepare`,
  `output_key`/`output_index`, and `i64`/`bool` dtypes/ranges (up to 4 fixes per round, re-checked
  through Gates 1–3), and feeds structured Gate 1–3 counterexamples back to Nemotron for up to 3
  rounds (`OPENASSEMBLER_DISCOVERY_ROUNDS`), failing closed on ambiguous or unsolvable repos.
- **Content-Addressed Discovery Cache:** Verified contracts are cached under
  `~/.cache/openassembler/discovery` (keyed by harness version, source digest, provider/model, and
  CLI hints; set `OPENASSEMBLER_DISCOVERY_CACHE=0` to disable or
  `OPENASSEMBLER_DISCOVERY_CACHE_DIR` to relocate) and re-checked through Gates 1–2 on load.

Choose one of three modes via `--discovery-assistant` on `compile`, `compiler`, `cnr`, `inspect`,
or `init`:

```bash
# 1. Offline local ML/RL policy + 3-gate CPU FX verification (zero API keys, zero network calls)
openassembler cnr my_repo --discovery-assistant local --verify --backend modal

# 2. Hybrid: runs local ML policy first; escalates to Nemotron only on abstention/failure
NVIDIA_API_KEY=... openassembler cnr my_repo --discovery-assistant hybrid --verify --backend modal

# 3. Direct NVIDIA Nemotron 3-round CEGIS harness (requires client-only NVIDIA_API_KEY)
NVIDIA_API_KEY=... openassembler cnr my_repo --discovery-assistant nemotron --verify --backend modal
```

- **`local` (Method 1):** Pure-stdlib calibrated linear/sigmoid policy (`discovery_policy.json`,
  20 AST/config features trained on a strictly disjoint 54-repo synthetic corpus under a compiler
  reward schedule and threshold-calibrated for `0%` incorrect proposals) plus 3-gate verification.
  No API key or network access required.
- **`nemotron` (Method 2):** Sends the AST repo map, extracted symbols, and bounded symbol-span
  excerpts from the client to NVIDIA Nemotron (`nvidia/nemotron-3.5-lightning-30b-a3b` by default;
  override via `OPENASSEMBLER_NEMOTRON_MODEL`,
  [NVIDIA API reference](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-5-lightning-30b-a3b-infer))
  inside the 3-gate micro-repair + 3-round CEGIS loop. `NVIDIA_API_KEY` stays strictly on the
  client (stripped from worker environments) and is never used during `--dry-run`.
- **`hybrid`:** Runs `local` first and escalates to `nemotron` only when the local policy abstains
  or fails verification—cutting simulated API calls by **63.0%** (`27 → 10`) while matching
  `17/17` full-contract recovery (`--dry-run` stays offline-only).

**Measured evaluation on the 21-repository held-out corpus** (17 solvable: 5 real `testcases/01..05`
without TOML + 12 complex custom repos; 4 negative/ambiguous/security repos; full methodology and
raw results in [discovery harness evaluation](../compiler_exp/discovery_harness/README.md)):

| Configuration | Evidence scope | Solvable recovery | Full-contract exact | Custom-op P / R | Incorrect proposals | Group C rejections | Repair / CEGIS lift | Median / P95 time | API calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_baseline` | Real static AST + CPU FX | 1/17 (5.9%) | 1/17 (5.9%) | 0% / 0% | 0/21 (0.0%) | 4/4 | 0.0% | 3.3 / 12.6 ms | 0 |
| `raw_nemotron_legacy` | Simulated LLM (6 KB, 7-field, no FX) | 5/17 (29.4%) | 1/17 (5.9%) | 0% / 0% | 12/21 (57.1%) | 1/4 | 0.0% | 0.5 / 1.4 ms\* | 20 |
| `local_ml_cegis` (`local`) | **Real offline ML + real CPU FX** | **15/17 (88.2%)** | **15/17 (88.2%)** | 100% / 66.7% | **0/21 (0.0%)** | **4/4** | 0.0% | 2352.6 / 4474.1 ms (cache: **5.4 ms**) | **0** |
| `nemotron_harness_cegis` (`nemotron`) | Simulated LLM + real CPU FX CEGIS | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4** | **+41.2% (7/17)** | 3633.1 / 7034.1 ms\* | 27 |
| `hybrid_local_plus_nemotron` (`hybrid`) | Real offline ML + simulated LLM + real CPU FX | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4** | +5.9% (1/17) | 3352.7 / 6977.6 ms\* | **10 (-63%)** |

*\*`deterministic_baseline` and `local_ml_cegis` are measured purely offline with real local ML
and real CPU FX preflight (two `.cu` custom-op cases verified via CPU eager + static `.cu`
`__global__` checks on macOS without `nvcc`). `raw_nemotron_legacy`, `nemotron_harness_cegis`, and
the `hybrid` escalation path use a deterministic fault/truncation/injection LLM stress profile so
all LLM rows exclude network RTT; live NVIDIA Nemotron API runs are supported via
`evaluate.py --live-nemotron` when `NVIDIA_API_KEY` is set. Security Gate 1 blocked **4/4 (100%)**
injection/traversal probes (`build_backend="ssh"`, `host`, `../etc/passwd`, `../../escape.cu`).*

Your explicit CLI options, `openassembler.toml` fields, and `--example-batch` archives always take
precedence. Assisted discovery runs strictly before CPU FX capture and has **zero impact on
compiled SM80 binaries or runtime execution**. After a successful build, review
`output/inferred-openassembler.toml` and `output/model-discovery.json` for the exact verified
contract and full provenance (provider, mode, rounds, repairs, gate statuses, confidence, and
cache status).

**Contents**

1. [What OpenAssembler does with a repository](#part-1-what-openassembler-does-with-a-repository)
2. [What works automatically vs. when you need an override](#part-2-what-works-automatically-vs-when-you-need-an-override)
3. [Preflight and repository layout](#part-3-preflight-and-repository-layout)
4. [The model file](#part-4-the-model-file)
5. [Configuration (`openassembler.toml`) and `openassembler init`](#part-5-configuration-openassemblertoml-and-openassembler-init)
6. [Custom GPU kernels](#part-6-custom-gpu-kernels)
7. [Launch specs: telling `run` how to call a kernel](#part-7-launch-specs-telling-run-how-to-call-a-kernel)
8. [Build, verify and run](#part-8-build-verify-and-run)
9. [What "verified" does and does not mean](#part-9-what-verified-does-and-does-not-mean)
10. [Troubleshooting](#part-10-troubleshooting)
11. [The example repositories](#part-11-the-example-repositories)
12. [Quick reference](#part-12-quick-reference)

---

## Part 1: What OpenAssembler does with a repository

OpenAssembler scans your repository statically (without importing or running your code) and
handles **two routes** in one build:

```text
your unmodified repository
├── model.py + train.py             ──►  MODEL route (zero-TOML discovery, or openassembler.toml)
│     nn.Module, dataclass config,       1. statically infers model, shapes/dtypes, loss, optimizer,
│     DataLoader / training loop            LR schedule, dropout/inplace/output selectors from source
│                                        2. traces forward once on CPU at fixed shapes (meta FX tracer)
│                                        3. derives backward, loss and optimizer step itself
│                                        4. compiles every operation to A100 SASS and checks against CPU (--verify)
│                                        5. writes output/inferred-openassembler.toml (source tree untouched)
│
├── kernels/*.py  (@kernel)         ┐
├── csrc/*.cu, kernels/*.cu         ├─►  KERNEL route
│     (incl. PyTorch extensions)    │    each __global__ / @kernel / .entry compiles to A100 SASS;
└── kernels/*.ptx                   ┘    PyTorch C++ host blocks are isolated automatically; the model
                                         can call a kernel (custom_op), or `run --spec` launches it standalone
```

Everything that runs on the GPU is machine code generated by OpenAssembler. There is no
fallback to Triton, Inductor, cuBLAS or ptxas-generated code: if something is not supported, the
build **fails with a message that names the line** instead of silently using another compiler. For
suggestions, you may raise an issue [*here*](https://github.com/lucialuka/OpenAssembler/issues).

### Three things to know before you start

1. **Your training script is read, not executed or compiled.** `train.py`, `DataLoader`s, and host
   loops are never executed during discovery or lowered to GPU code. Instead, OpenAssembler
   statically inspects them to infer your model constructor, batch shapes/dtypes, loss, optimizer,
   learning-rate schedule, and training flags, and builds its own native GPU training step from
   that contract. You can override anything with CLI flags or `openassembler.toml`.
2. **All shapes are fixed.** A compiled model is specialised to the exact input shapes you give
   (batch size and sequence length included) so OpenAssembler can emit shape-specialised GEMM and
   buffer plans. A different batch size means a different build.
3. **Your model can call your own kernels.** Pair a function, class method, or
   `torch.autograd.Function` that `forward` calls with a Python `@kernel`, CUDA `.cu` (including
   PyTorch C++ extension `.cu` files), or `.ptx` kernel. OpenAssembler launches your compiled kernel
   inside the model—with your backward kernel or a derived gradient—and verifies it against the
   PyTorch reference you already have. See [6E](#6e-calling-your-kernels-from-the-model).

### What you get for each route

| | Model route | Kernel route |
|---|---|---|
| Input | an `nn.Module` (discovered automatically or named in `openassembler.toml`) | `@kernel` functions, `.cu`/`.cpp` with `__global__` (incl. PyTorch extension `.cu`), `.ptx` |
| Needs a GPU to build? | no (CPU capture), verification runs on an A100 | no |
| Check at build time | `--verify`: CPU reference for outputs, gradients, weights, optimizer state, custom ops | `--verify`: SASS emulator vs PTX interpreter, bit for bit |
| Run | `run REPO` replays the saved plan for the configured number of steps | `run REPO --spec launch.json` launches the kernels and, with a `reference`, checks their outputs |

---

## Part 2: What works automatically vs. when you need an override

Start by running `inspect my_repo --preflight` on your unmodified repository. Most common PyTorch
and CUDA-extension idioms now work without touching source files:

| Repository pattern | Works automatically? | Override or fallback when needed |
|---|---|---|
| Standard `nn.Module` + `train.py` (mode, shapes, `DataLoader`/`TensorDataset`/custom `Dataset`/dict batches, `i64`/`bool` inputs, `MSELoss`/`CrossEntropyLoss`, `SGD`/`Adam`/`AdamW`, LR schedule, `clip_grad_norm_`) | **Yes** (zero-TOML discovery; saves `output/inferred-openassembler.toml`) | Pass CLI overrides (`--train`, `--infer`, `--lr`, `--steps`, `--clip-grad-norm`, …), run `init`, or write a partial/full `openassembler.toml` ([Part 5](#part-5-configuration-openassemblertoml-and-openassembler-init)) |
| `@dataclass` or `SimpleNamespace` model configs (`GPT(GPTConfig())`) | **Yes** (inferred as `factory_config`) | Set `factory_config`, `factory_args`, or `factory_kwargs` in `[model]` ([Part 4A](#a-the-factory-and-configuration-objects)) |
| Models returning `(logits, loss)` tuples or `{"logits": ...}` dicts; optional kwargs like `targets=None` / `attention_mask=None` | **Yes** (`output_index` / `output_key` inferred; omitted kwargs bound via `concrete_args`) | Override `output_index` or `output_key` in `[model]` ([Part 5](#commonly-used-model-fields)) |
| `nn.MultiheadAttention`, GQA (`enable_gqa=True`), `nn.RMSNorm`, `F.pad`, `tril`/`triu`, `stack`, `repeat`/`repeat_interleave`, `arange`/`ones`/`zeros`/`full`, `bool`/`i64` buffers, `x.size()` arithmetic | **Yes** (meta-backed FX tracer + native kernels) | Unsupported ops fail with file + line ([Part 4C](#c-which-operations-are-supported), [4D](#d-when-you-need-an-override-or-small-edit)) |
| `nn.Dropout(p>0)` in training, `inplace=True` activations, `+=`/`-=`/`*=`/`/=` | **Yes** (`dropout = "rng"` Philox-4x32-10 RNG; `allow_inplace = true` SSA lowering) | Set `dropout = "eval"` or `"error"`, or `allow_inplace = false` in `[model]` |
| 3-D / N-D cross-entropy (`[B, T, V]`), `ignore_index`, `label_smoothing` | **Yes** (small and wide vocabularies) | Set `ignore_index` / `label_smoothing` explicitly in `[model]` |
| PyTorch C++ extension `.cu` files (`#include <torch/extension.h>`, `AT_DISPATCH_*`, `<<<...>>>`, `PYBIND11_MODULE`) | **Yes** (`cppfront` auto-isolates host blocks + supplies stub headers with `#line` preserved) | Only `__global__`/`__device__` code compiles; wire into the model via `[[model.custom_ops]]` ([6B](#6b-cuda-cc-kernels), [6E](#6e-calling-your-kernels-from-the-model)) |
| Custom `torch.autograd.Function` | Detected by preflight; `autograd_functions = "differentiate"` differentiates forward automatically when valid | Register forward/backward kernels via `custom_op` / `[[model.custom_ops]]` ([6E](#6e-calling-your-kernels-from-the-model)) |
| Third-party Python imports (and guarded `try: import ... except ImportError:` optional GPU extensions) | **Yes** on Modal (required packages installed automatically; optional `try/except ImportError` and GPU-only packages skipped) | Add hidden dynamic imports to `requirements = [...]` in `[model]` ([Part 4A](#a-the-factory-and-configuration-objects)) |
| Triton (`@triton.jit`) or Numba (`@cuda.jit`) kernels | **No** (detected and warned by `inspect --preflight`) | Run `init --scaffold-kernels` to generate starter `@kernel` files under `oa_kernels/`, then complete the math ([6A](#6a-python-kernels)) |
| Dynamic shapes, data-dependent `if`/`while`, general gather/scatter, autocast, parameter groups, distributed training | **No** (still outside the current compiler contract) | Use fixed shapes, `torch.where` for masks, an explicit matrix precision, and one optimizer group. [Model numerics](MODELS.md#numerics) |

---

## Part 3: Preflight and repository layout

### Run preflight first (free, no GPU)

Before editing anything or starting a build, run:

```text
inspect my_repo --preflight
inspect my_repo --preflight --json
```

`inspect` never touches a GPU, and static AST analysis never executes your code. With
`--preflight` it checks:

- **Discovered model & training contract**: entrypoint, factory (including `@dataclass` /
  `SimpleNamespace` configs), input shapes/dtypes/ranges, CNN/Transformer shape hints, mode, loss
  (`ignore_index`, `label_smoothing`), optimizer, learning-rate schedule, and output selector
  (`output_key` / `output_index`).
- **Traps and configuration hints**:
  - `ADAM_ZERO_GRAD_BIAS_TRAP`: warns when Adam/AdamW trains a model with
    `nn.MultiheadAttention(bias=True)`, a QKV `Linear(bias=True)`, or a `Linear(bias=True)`
    feeding `LayerNorm`/`RMSNorm` (where key/pre-norm biases receive ~0 true gradient, which
    Adam's `1 / (sqrt(v) + eps)` amplifies).
  - Unregistered `torch.autograd.Function` classes (need `autograd_functions = "differentiate"` or
    `[[model.custom_ops]]`).
  - `Dropout(p>0)` sites (need `dropout = "rng"` or `"eval"` in training).
  - `inplace=True` activations (need `allow_inplace = true`).
  - Foreign `@triton.jit` / `@cuda.jit` kernels (offers `openassembler init --scaffold-kernels`).
- **Automatic handling notes (`info`)**: PyTorch C++ extension `.cu` files (detected
  `torch/extension.h`, `ATen/...`, `PYBIND11_MODULE`, `<<<...>>>`) handled automatically by
  `cppfront` host isolation.
- **Hard blockers** (exit code 1): `while` loops in `forward`, data-dependent `if` conditions
  (`.item()`, `.any()`, `.sum()`, `.is_cuda`, ...), and known unsupported PyTorch ops (`cumsum`,
  `topk`, `sort`, `einsum`, `grid_sample`, `interpolate`, `nn.LSTM`/`GRU`/`RNN`/`Transformer`).
- **Live CPU FX preflight** (`fx_preflight`): if `torch` is installed in your active Python
  environment, preflight also traces the model on CPU locally to surface graph issues or trainable
  parameters with zero gradient before any Modal upload.

### Repository layout

OpenAssembler finds models and kernels by scanning file contents, so existing repository layouts
(flat, `src/`, packages, `csrc/`, `kernels/`) work as-is. A typical layout when you add optional
OpenAssembler files:

```text
my_repo/
├── model.py                  # your nn.Module (plus optional @dataclass config)
├── train.py                  # your training script (read statically by discovery, never executed)
├── csrc/ or kernels/         # custom GPU kernels (@kernel .py, .cu incl. PyTorch ext, .ptx)
├── openassembler.toml        # OPTIONAL: only needed for overrides, custom_ops, or disambiguation
├── oa_kernels/               # OPTIONAL: starter @kernel stubs from `init --scaffold-kernels`
├── launch/                   # OPTIONAL: launch specs for standalone `run --spec` (Part 7)
└── .gitignore                # should contain: output/
```

### How OpenAssembler decides which files to look at

- **In a Git repository** it considers tracked files plus untracked files that are not ignored.
  A file matched by `.gitignore` is invisible to it. If a kernel is "not found", check
  `git check-ignore -v path/to/kernel.py`.
- **Outside Git** it walks the directory tree.
- In both cases it **skips**: hidden files and folders (names starting with `.`), the folders
  `output`, `build`, `dist`, `venv`, `.venv`, `node_modules`, `__pycache__`, `.pytest_cache`,
  `.mypy_cache`, `.ruff_cache` and `.tox`, symbolic links, and anything outside the repository.
  **Do not put kernels in a folder called `build` or `dist`.**
- A `.py` file is treated as a kernel file **only if it contains a top-level function decorated
  with `@kernel`**. Files without one (like `model.py` and `train.py`) are listed as
  "`.py` without `@kernel`" and skipped by the kernel compiler.
- A `.cuh` file counts only if it directly contains a `__global__` function; a
  `.cu`/`.cpp`/`.cc`/`.cxx`/`.c` file counts if it contains `__global__` directly or via a
  bounded local header include (PyTorch extension host wrappers around `__global__` kernels
  are allowed and isolated automatically); a `.ptx` file counts only if it contains an `.entry`.
- For remote builds the repository is uploaded (limit 256 MiB and 20,000 files; Git-ignored
  files, environments and the `output/` folder are left out).

---

## Part 4: The model file

### A. The factory and configuration objects

OpenAssembler imports your model file **on a CPU worker**, instantiates your module, and captures
what it does. You do **not** have to rename your model class to `create_model()`:

1. **Direct classes, factories, and config objects all work.** Any top-level `nn.Module` class or
   factory function works—with default arguments, literal arguments (`factory_args`/`factory_kwargs`),
   or a `@dataclass` / `types.SimpleNamespace` config object (`GPT(GPTConfig())`,
   `Model(SimpleNamespace(dim=32, ...))`). Static discovery detects these automatically and records
   them under `factory_config` when needed.
2. **CPU float32 parameters.** Capture runs on CPU: a factory that calls `.cuda()` is rejected
   (`native model factories and capture must run on CPU; GPU work starts in the OA runtime`).
   Trainable parameters must be CPU float32 (registered buffers may be `float32`, `int64`, or
   `bool`). If a factory creates CPU FP16/BF16/FP64 weights or buffers, set
   `prepare = "auto_cpu_fp32"` in `[model]` to cast them to contiguous CPU float32 automatically
   instead of editing the factory.
3. **Side-effect-free imports.** Importing the model file should not download datasets, initialize
   CUDA, or launch training; keep those under `if __name__ == "__main__":`.
4. **Automatic third-party imports on Modal.** The Modal worker includes PyTorch 2.7.1, NumPy and
   einops, and automatically installs third-party packages imported by your model file or local
   modules (pinned from `requirements.txt` / `pyproject.toml` when present; printed as
   `model worker packages: …`). Optional imports guarded by `try: ... except ImportError:` (and
   GPU-only packages such as `triton`, `numba`, `flash_attn`, `bitsandbytes`, `xformers`,
   `pybind11`) are automatically skipped. Add packages hidden behind dynamic imports with
   `requirements = ["pkg==1.2"]` in `[model]`. On an SSH A100 host (`--backend user@host`), the
   model's packages must already be installed there.
5. **Local helper modules.** The entire repository is uploaded, and the repository root, the entry
   file's directory, and `src/` are on `sys.path`.

### B. Fixed shapes and meta-backed FX capture

Every compiled build is specialised to one exact set of input shapes (batch size and sequence
length included). Inside `forward`, OpenAssembler's meta-backed FX tracer (`OAFxTracer`) tracks
concrete tensor shapes and dtypes during tracing, so idiomatic PyTorch code works without manual
shape constants:

- `B, T, C = x.size()`, `hd = C // self.n_head`, `self.bias[:, :, :T, :T]`,
  `torch.arange(0, T, dtype=torch.long, device=x.device)`, and `torch.ones(T, T)` all resolve
  statically to concrete dimensions during capture.
- Optional `forward` parameters that are omitted at capture time (such as `targets=None` or
  `attention_mask=None`) are bound automatically via `concrete_args` so `if targets is not None:`
  and `if attention_mask is not None:` trace cleanly.
- Python `if`/`for` over static configuration (`if self.use_norm:`, `for block in self.blocks:`)
  works during capture.
- Python `if`/`while` depending on **runtime tensor values** (`if x.sum() > 0:`, `while ...:`)
  cannot be traced by FX. Replace value branches with `torch.where(...)` or arithmetic.
- Handling multiple batch sizes or sequence lengths requires one compiled build per shape.

### C. Which operations are supported

Quick engineering guide below; the complete, authoritative operator matrix lives in
[MODELS.md](MODELS.md#supported-operations). Every supported operation has a native forward kernel,
backward pass, and CPU reference.

| Area | Works today | Not supported today |
|---|---|---|
| Linear algebra | `nn.Linear`, `matmul`/`mm` (rank 2–5, batch broadcasting), `bmm` with equal batches | – |
| Convolution & pooling | `Conv1d` and `Conv2d` (grouped/depthwise, numeric zero padding or `same`/`valid`), `ConvTranspose1d` and `ConvTranspose2d` (groups, static `output_padding` or module `output_size`), `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d(1)` | 3D convolution and transposed convolution, pooling dilation/`ceil_mode`/indices |
| Activations & arithmetic | ~20 activations (`ReLU`, `SiLU`, `GELU`, `LeakyReLU`, `Hardtanh`, …; `inplace=True` with `allow_inplace = true`), `+ - * /` (broadcast rank ≤ 8), `+= -= *= /=` (lowered in SSA form), `sin`/`cos`, comparisons, `where`, `masked_fill`, `tril`/`triu` (rank 2–5), `f32`/`i64`/`bool` casts | gather/scatter, advanced indexing, `einsum`, `cumsum`, `topk`, `sort` |
| Reductions & norms | Static-axis `sum`/`mean`, `softmax`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`, `BatchNorm1d/2d/3d` (training running-state updates and eval running stats) | arbitrary mutable buffers and eval InstanceNorm with running stats |
| Shapes, padding & RNG | `reshape`/`view`/`permute`/`transpose`/`t` (rank 2–5), `cat`/`stack`/`repeat`/`repeat_interleave` (rank 1–5), `chunk`/`split`, basic indexing (`f32`/`i64`/`bool`), constant `F.pad` (rank 1–5), `Dropout` (`dropout = "rng"` Philox RNG or `"eval"`), forward constants (`arange`/`ones`/`zeros`/`full`, up to 1,048,576 ($2^{20}$) elements) | dynamic shapes, data-dependent `if`/`while`, non-constant `F.pad` modes |
| Embeddings & attention | `nn.Embedding`, `nn.EmbeddingBag` (sum/mean, 1-D ids + offsets), `nn.MultiheadAttention` (rank 2/3, masks, causal), `F.scaled_dot_product_attention` (incl. `enable_gqa=True`, `is_causal`, Boolean masks) | `MultiheadAttention` `bias_k`/`bias_v`/`add_zero_attn`; fused FlashAttention kernel |
| Data-dependent indexing | `torch.gather` or `x.gather` with int64 indices and a fixed axis. Repeated indices contribute to the dense FP32 gradient. | General scatter, tensor indexing expressions, `gather(sparse_grad=True)` |
| Outputs, losses & training | Single tensor, tuple/list, or dict outputs (`output_index`/`output_key`); MSE and N-D `cross_entropy` (`ignore_index`, `label_smoothing`); SGD, Adam, AdamW, `lr_schedule`, pure-OA `clip_grad_norm`; FP32, FP16 or BF16 matrix operands; registered `custom_op`s | class weights, parameter groups, autocast, multi-GPU |

If something is on the right-hand side, the build fails with
`<file>:<line> in forward: unsupported native model node ...` naming the exact line.

An encoder–decoder can keep its existing PyTorch `ConvTranspose1d` or
`ConvTranspose2d` layers. For example, `self.up(x, output_size=skip.shape)` can
use the skip tensor's shape when it is known during capture. A functional
`F.conv_transpose2d` call can supply static `output_padding`. Supply an
example batch with the shape you intend to deploy. Training differentiates
the transposed convolution with respect to its input, weights, and bias.

### D. When you need an override or small edit

Most former rewrites (such as replacing `nn.MultiheadAttention`, GQA, `F.pad`, `Dropout`,
`inplace=True`, `(logits, loss)` / dict outputs, `ignore_index`, `label_smoothing`, dataclass
configs, or stripping PyTorch headers from `.cu` files) are **no longer needed**. Here is what
still needs a config option or a source change:

| Pattern in your repo | What happens | Recommended action |
|---|---|---|
| `nn.Dropout(p>0)` in training | Zero-TOML discovery sets `dropout = "rng"` automatically; explicit TOML defaults to `dropout = "error"` | Set `dropout = "rng"` (stateless Philox-4x32-10 device RNG) or `dropout = "eval"` in `[model]` |
| `ReLU(inplace=True)`, `SiLU(inplace=True)`, `out += identity` | Zero-TOML discovery sets `allow_inplace = true` automatically; explicit TOML defaults to `false` | Set `allow_inplace = true` in `[model]` (safe SSA lowering) |
| Custom `torch.autograd.Function` in training | Detected by preflight; explicit TOML defaults to `autograd_functions = "error"` so your custom backward is not silently skipped | Set `autograd_functions = "differentiate"` if its backward is the exact derivative of its forward, or register forward/backward kernels with `custom_op` / `[[model.custom_ops]]` ([6E](#6e-calling-your-kernels-from-the-model)) |
| Model returns `(logits, loss)` or `{"logits": ...}` | Zero-TOML discovery infers `output_index` / `output_key` automatically | In an explicit TOML, set `output_index = 0` or `output_key = "logits"` |
| Model creates CPU FP16/BF16/FP64 weights/buffers | Rejected under default `prepare = "strict"` | Set `prepare = "auto_cpu_fp32"` in `[model]` (note: `.cuda()` inside `__init__` is still rejected) |
| `ADAM_ZERO_GRAD_BIAS_TRAP` (Adam/AdamW + `nn.MultiheadAttention(bias=True)` or QKV/pre-norm bias) | Preflight warns; during `--verify`, gradients and moments are checked strictly and an exact propagated Adam zero-grad rounding bound is applied only to zero-gradient noise-floor elements (logged as `adam_zero_grad_conditioned`) | Usually no edit needed for `--verify`; prefer `bias=False` on QKV/pre-norm projections if you want strictly zero conditioning noise, or widen `atol` if a borderline case still trips |
| `nn.BatchNorm2d` in training | Updates running mean, variance and batch count in the compiled step | Keep the PyTorch layer and its momentum settings. See [BatchNorm running state](MODELS.md#batchnorm-running-state) for evaluating trained state. |
| `if tensor.sum() > 0:` or `while` in `forward` | Blocked by preflight / FX control-flow error | Replace with `torch.where(...)` or fixed-length operations |
| Call to a compiled CUDA extension / Triton / Numba kernel in `forward` | Not FX-traceable directly | Register the call as a [custom op](#6e-calling-your-kernels-from-the-model) pointing at your `.cu` (auto-isolated) or `@kernel` implementation + CPU PyTorch reference |
| Unsupported PyTorch op (e.g. `einsum`, `topk`, gather/scatter, `LSTM`) | Build fails naming file and line | Rewrite with supported ops, or register a `custom_op` |
| Multiple models or ambiguous input shapes in repo | Discovery asks you to disambiguate | Select the factory with `--entrypoint FILE:FACTORY` and provide `--input-shapes '[[...]]'` or an example batch |

### E. Input data and what "training" means here

By default, the CLI generates synthetic inputs from the configured shapes,
dtypes and ranges. Use `--example-batch` to verify the model with inputs from
your own data loader, including related tensors such as tokens and attention
masks. Export the batch from your existing data pipeline. The model source
and its forward signature can stay as they are.

For a model that selects rows or columns with one index tensor, export the
index as a one-dimensional `int64` array. Expressions such as
`features[:, positions]` and `torch.index_select(features, 1, positions)`
use that vector directly. A repository can also declare it in `example_inputs`
with a fixed-shape `torch.randint` call. Use bounds valid for the selection
axis. Bracket indexing can use negative positions.

When every input row uses the same shortlist of output classes,
`self.project(features)[..., positions]` also lets the compiler skip
unrequested scores on supported shapes. The optimization applies if the
full projection has a single consumer. During training on eligible shapes,
the backward pass can work from the shortlist directly. Signed indices and
repeated picks follow the same PyTorch semantics, and parameter gradients have
the shapes expected by the optimizer. [Linear and indexing operators](MODELS.md#supported-operations)

For a model called as `model(features, mask)`, save one NumPy archive per
batch. Number the inputs in the same order as the positional arguments.
The optional `target` below is for a training run.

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

For inference, save just the input arrays and use `--infer` on the compile
command if you need to override the discovered mode. If several factories
match, add `--entrypoint FILE:FACTORY`.

The first batch supplies the shapes and dtypes for compilation. Inputs accept
`float32`, `int64` and Boolean arrays. Cross-entropy targets are `int64` with
the output shape minus its last (class) dimension. MSE targets are `float32`
and match the selected output shape. Training generates targets if you omit
them.

Add `--dry-run` to the compile command to see the selected model and input
shapes before starting a worker.

Repeat `--example-batch` to verify several batches. Their input shapes and
dtypes must match because each build has a fixed input signature. Verification
cycles through the batches in command-line order for the configured step count.
`cnr` uses the same batch files for both build and replay. A separate `run`
uses synthetic data by default. Pass the same or another matching archive to
test real inputs. The batch files are sent to the selected worker for each
command and stay outside the saved source and deployment bundles. Install NumPy
where you run the CLI and on a self-managed GPU worker.

Use the [Python API](MODELS.md#python-api) to feed a live data loader into a
longer training run.

---

## Part 5: Configuration (`openassembler.toml`) and `openassembler init`

You usually do **not** need to write `openassembler.toml` by hand:

1. **Zero-TOML builds.** Point `compile` or `cnr` directly at your unmodified repository. Static
   discovery infers the model, shapes/dtypes/ranges (including `DataLoader`, `TensorDataset`,
   custom `Dataset`s, and dict batches), training mode, loss, optimizer, learning-rate schedule,
   `clip_grad_norm_`, output selector, and ergonomics flags (`dropout`, `allow_inplace`,
   `autograd_functions`, `factory_config`) from your source files. On success, OpenAssembler saves
   the exact contract to `output/inferred-openassembler.toml` (and `output/model-discovery.json`)
   without modifying your source tree.
2. **Partial `openassembler.toml` completion.** You do not need to repeat every discovered field
   just to add one override: a partial `openassembler.toml` (for example containing only
   `[[model.custom_ops]]` or `[model]\nsteps = 8`) automatically fills in missing fields from
   discovery without clobbering your explicit keys. A complete TOML that sets both `entrypoint`
   and `input_shapes` never injects scaffolding.
3. **Generate a minimal editable config with `init`.** `init` omits default boilerplate so the
   generated file stays short:

   ```text
   init my_repo --dry-run                 # preview without writing anything
   init my_repo --backend modal           # writes minimal openassembler.toml (--force to overwrite)
   init my_repo --scaffold-kernels        # also creates starter @kernel stubs under oa_kernels/ for Triton/Numba
   ```

4. **One-off CLI overrides.** Override discovery or `openassembler.toml` for a single `compile`
   or `cnr` invocation without editing files: `--entrypoint FILE:FACTORY`,
   `--input-shapes '[[...]]'`, `--train` / `--infer`, `--model-math`, `--loss mse|cross_entropy`,
   `--optimizer sgd|adam|adamw`, `--lr FLOAT`, `--steps INT`, `--clip-grad-norm FLOAT`,
   `--dropout error|eval|rng`, `--allow-inplace`, `--prepare strict|auto_cpu_fp32`, and
   `--autograd-functions error|differentiate`.

### Example configurations

Inference (minimal override):

```toml
[model]
entrypoint = "model.py"
factory = "Net"
input_shapes = [[17, 8]]
```

Training (e.g. a tiny language model with dataclass config, 3-D cross-entropy, and Philox dropout):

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
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.01
lr_schedule = { name = "cosine", min_lr = 0.0001 }
factory_config = { module = "model", class = "GPTConfig", kwargs = { block_size = 16, vocab_size = 64, n_layer = 2, n_head = 4, n_embd = 32, dropout = 0.1, bias = true } }
build_backend = "modal"
```

### Commonly used `[model]` fields

The complete `[model]` TOML specification (all 30+ fields, defaults, optimizer options, and
constraints) lives in [MODELS.md](MODELS.md#configuration). The fields engineers set or override
most often:

| Field | Default | What it controls |
|---|---|---|
| `entrypoint`, `factory`, `factory_config` | discovered / `create_model` | Python file, top-level class/function, and `@dataclass`/`SimpleNamespace` config constructor |
| `input_shapes`, `input_dtypes`, `input_ranges` | discovered / `f32`, `[0, 1)` | Exact fixed shapes ($\le 2^{28}$ elements), dtypes (`f32`, `i64`, `bool`), and signed `[lo, hi)` ranges for `i64` verification inputs |
| `mode`, `loss`, `ignore_index`, `label_smoothing` | `inference`, `mse`, none, `0.0` | `training` compiles backward + optimizer; `cross_entropy` handles rank-2+ `[..., classes]` logits |
| `output_key` / `output_index` | none | Selects loss tensor when model returns a dict or tuple/list |
| `dropout`, `allow_inplace`, `prepare`, `autograd_functions` | `"error"`, `false`, `"strict"`, `"error"` | Set `dropout = "rng"` (Philox RNG, requires `execution = "direct"`), `allow_inplace = true` (`inplace=True` activations), `prepare = "auto_cpu_fp32"` (auto-cast CPU weights/buffers; `.cuda()` still rejected), `autograd_functions = "differentiate"` |
| `optimizer`, `learning_rate`, `clip_grad_norm`, `lr_schedule` | `sgd`, `0.01`, none, none | `sgd`/`adam`/`adamw`; pure-OA `clip_grad_norm` (direct execution); `lr_schedule` (`constant`/`linear`/`cosine`/`step`, `step_size >= 1`) |
| `steps`, `rtol`, `atol`, `math`, `execution` | `3`, `1e-4`, `1e-5`, `fp32`, `direct` | Verification steps (`1..1000`), tolerances, `f16_rne_f32_accum`, `bf16_rne_f32_accum` or `tf32x3_f32_accum`, `cuda_graph` (plain SGD only; rejects `EmbeddingBag`, `lr_schedule`, `dropout = "rng"`, `clip_grad_norm`) |
| `build_backend`, `host`, `gpu`, `budget`, `requirements`, `custom_ops` | `auto`, –, `A100-40GB`, `900`, detected, none | Target backend, pip packages not statically importable, and `[[model.custom_ops]]` tables ([6E](#6e-calling-your-kernels-from-the-model)) |

### Matrix precision

Start with the default FP32 policy. On A100, pass
`--model-math bf16_rne_f32_accum` or set `math = "bf16_rne_f32_accum"`
in `[model]` to round the inputs of linear and matrix products to BF16
while keeping model inputs, weights, outputs and optimizer state in FP32.
Use `--example-batch` with `--verify` to check representative data.
The performance benefit and numerical difference depend on the model.
Recompile an existing BF16 bundle to pick up new kernel selections.
[BF16 semantics and A100 measurements](MODELS.md#numerics)

Try `--model-math tf32x3_f32_accum` for eligible large forward linear
projections. This mode keeps FP32 gradients and compares the result with the
FP32 model when you pass `--verify`. [TF32 selection rules](MODELS.md#compensated-tf32-projections)

### Loss and optimizer

- **Regression** (`loss = "mse"`): the model returns a tensor (or selects one via
  `output_key`/`output_index`) and the target has the same shape.
- **Classification** (`loss = "cross_entropy"`): the model returns logits shaped `[..., classes]`
  (2-D `[batch, classes]` or 3-D `[batch, seq, classes]` directly, without needing manual
  flattening). `ignore_index` and `label_smoothing` work natively for both small and wide (>1024)
  vocabularies.
- Your training loop may use any loss or optimizer; discovery infers standard PyTorch choices
  automatically, and `[model]` lets you override what gets compiled.

### Choosing hyper-parameters for verification

`--verify` runs `steps` real optimizer steps on the CPU and the GPU and compares every output,
gradient, weight and optimizer moment. Keep `steps` small (3–8). Keep `learning_rate` modest;
huge values make tiny float differences grow. If preflight reports `ADAM_ZERO_GRAD_BIAS_TRAP`, see
[Part 4D](#d-when-you-need-an-override-or-small-edit).

---

## Part 6: Custom GPU kernels

OpenAssembler compiles three kernel languages. Pick whichever you already have.

| You have | What to do |
|---|---|
| A Python function that describes one GPU thread | write it as a **`@kernel`** (this guide, 6A) |
| CUDA C/C++ (`__global__`) | put it in a `.cu`/`.cpp` file, use `extern "C"` (6B) |
| PTX | a `.ptx` file with `.entry` works as is (6C) |

### 6A. Python kernels

#### The rules, in one list

1. **Every custom Python kernel is a top-level function decorated with `@kernel`.** A function
   that uses `tid_x()` and friends without the decorator is reported as a warning by `inspect`
   and `compile` (so are Numba `@cuda.jit` and Triton `@triton.jit` kernels; run
   `openassembler init my_repo --scaffold-kernels` to generate starter `@kernel` files under
   `oa_kernels/` without overwriting existing stubs, then fill in the kernel math).
2. **Every parameter has a type annotation.** Arrays are `Array(f32)`, `Array(i32)`, … (and
   storage types `Array(f16)`, `Array(bf16)`, `Array(i8)`, `Array(u8)`, `Array(i16)`,
   `Array(u16)`); scalars are `i32`, `u32`, `i64`, `u64`, `f32`.
3. The file is **parsed, never imported or run**. Top-level code, `print`, `import numpy` and
   anything else outside the kernel bodies is irrelevant to the compiler (and is not executed).
4. **A kernel describes one thread.** Thousands of threads run it at once; they find their own
   work with `tid_x()`, `ctaid_x()`, `ntid_x()`.
5. **Types do not mix.** `int` and `float` need `float(i)` / `int(x)`. Floats are 32-bit.
6. Stay inside the subset described next. Anything else fails with a message naming the line.

```python
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, ntid_x, tid_x


@kernel
def add_vectors(a: Array(f32), b: Array(f32), out: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()      # my global element index
    if i < n:                                # the grid is rounded up, so guard the tail
        out[i] = a[i] + b[i]
```

Import `kernel` and the types (`Array`, `f32`, `i32`, …) from `openassembler.pyfront`. The
thread intrinsics (`tid_x()` …) also work without an import, but importing them keeps editors
and linters quiet. Discovery recognises `@kernel` (imported from `openassembler.pyfront`) and
`@pyfront.kernel` after `import openassembler.pyfront as pyfront`.

#### What the kernel language supports

Summary below; the complete language specification (all `math.*` functions, semantics, and limits)
is in [KERNELS.md](KERNELS.md#typed-python-kernels).

| Supported | Notes |
|---|---|
| Parameters: `Array(f32/i32/u32/i64/u64/bool)`, `Buffer(...)` views, scalars `i32/u32/i64/u64/f32/bool` | `Buffer(f32, (8, 16))` gives a checked multi-dimensional view indexed `x[row, col]` |
| Storage arrays `Array(f16)`, `Array(bf16)`, `Array(i8)`, `Array(u8)`, `Array(i16)`, `Array(u16)` | values load as `f32` (halves) or `i32`; stores round to nearest even exactly like `tensor.half()` / `.bfloat16()`, integers wrap |
| Arithmetic, control flow & math | `+ - * / // % **`, chained comparisons, `if`/`elif`/`else`, `for range` (const step), static tuple loops, `while`, `sqrt`, `exp`/`log`/`tanh`/`rsqrt`/`sin`/`cos`/`tan`/`erf`, `math.floor`/`ceil`/`trunc`, `v if c else w` |
| Shared memory, barriers, atomics & warp shuffles | `shared_array(f32, 256)` / `(16, 16)` (≤ 48 KB), `syncthreads()`, `atomic_add` (incl. `f32`), `atomic_max`/`min`/`exchange`/`compare_exchange`, full-warp `shfl_down`/`up`/`xor`/`idx`, `laneid()`, `nctaid_*()` |
| Helpers & constants | `@device` pure scalar helpers (same file or local package via `SourceGraph`), `Final` compile-time constants, 3-D `tid_*`/`ctaid_*`/`ntid_*` |

**Not supported** (each is rejected with a message naming the line):

| You wrote | Write instead |
|---|---|
| `math.gamma`, `math.log1p`, other `math` functions | the message lists what exists; compose it from those |
| `f16`/`bf16`/`f64` **scalar** parameters or arithmetic | storage arrays of `f16`/`bf16` with `f32` arithmetic; pass scalars as `f32` |
| classes, lists, dicts, `numpy`/`torch` calls, ordinary Python function calls, recursion, `print` | only `@device` helpers; everything else is rejected |
| `for i in range(a, b, step)` with a variable `step` | a `while` loop |
| float `//` and `%` | `int(x) // int(y)` if that is what you mean |
| `x ** n` with an integer `x` and a variable `n` | `float(x) ** n` (approximate) or a loop |

#### Translating CUDA C to OpenAssembler Python

| CUDA C | OpenAssembler Python |
|---|---|
| `threadIdx.x` / `blockIdx.x` / `blockDim.x` | `tid_x()` / `ctaid_x()` / `ntid_x()` (also `_y`, `_z`) |
| `float*`, `const float*` | `Array(f32)` |
| `int` / `unsigned` / `long long` / `float` | `i32` / `u32` / `i64` / `f32` |
| `__shared__ float s[256];` / `s[16][16]` | `s = shared_array(f32, 256)` / `shared_array(f32, (16, 16))` at the top of the kernel |
| `__syncthreads();` | `syncthreads()` |
| `atomicAdd(&c[b], v)` (int or float), `atomicMax` | `atomic_add(c, b, v)`, `atomic_max(c, b, v)` |
| `expf`, `logf`, `tanhf`, `sqrtf`, `rsqrtf`, `sinf`, `cosf`, `erff`, `floorf` | `exp`, `log`, `tanh`, `sqrt`, `rsqrt`, `sin`, `cos`, `erf`, `float(math.floor(x))` |
| `__shfl_down_sync(0xffffffff, v, o)`, `__shfl_xor_sync` | `shfl_down(v, o)`, `shfl_xor(v, o)` |
| `gridDim.x` | `nctaid_x()` |
| `const __half* x` + `__half2float(x[i])` | `x: Array(f16)` and `x[i]` (already `f32`) |
| `c ? a : b` | `a if c else b` |
| `fminf`, `fmaxf`, `fabsf` | `min`, `max`, `abs` |
| `if (i < n) {...}` | `if i < n:` |
| `for (int k = 0; k < n; ++k)` | `for k in range(0, n):` |
| `(float)i`, `(int)x` | `float(i)`, `int(x)` |
| `__device__ float f(float x)` | `@device` + `def f(x: f32) -> f32:` with one final `return` |

#### Pattern 1: elementwise kernel (one thread per element)

From [`testcases/01_tabular_residual_regressor/kernels/activations.py`](../testcases/01_tabular_residual_regressor/kernels/activations.py):

```python
@device
def gelu_tanh(v: f32) -> f32:
    return 0.5 * v * (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)))


@kernel
def bias_gelu(x: Array(f32), bias: Array(f32), out: Array(f32), rows: i32, cols: i32):
    """out[r, c] = gelu(x[r, c] + bias[c]) for a row-major [rows, cols] matrix."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        out[i] = gelu_tanh(x[i] + bias[i % cols])
```

Launch with `block = 256` and `grid = ceil(rows * cols / 256)`. Multi-dimensional data is
indexed by hand (`row * cols + col`) in flat `Array`s.

#### Pattern 2: a block reduces with shared memory

From [`testcases/01_tabular_residual_regressor/kernels/reduce.py`](../testcases/01_tabular_residual_regressor/kernels/reduce.py):

```python
@kernel
def mse_partial(pred: Array(f32), target: Array(f32), partial: Array(f32), n: i32):
    """partial[block] = sum of (pred - target) ** 2 over this block. Block size 256."""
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
        syncthreads()                         # outside the `if`: every thread must reach it
    if t == 0:
        partial[ctaid_x()] = scratch[0]
```

Two rules that catch people:

- `syncthreads()` must not sit under a condition that depends on the thread index. The
  compiler rejects it: *syncthreads() is reached under thread-dependent control flow … otherwise
  it deadlocks*. Put the barrier **after** the `if`, as above.
- A kernel written for a particular block size (256 here) is only correct when launched with
  that block size. Write the required size in the docstring and in the launch spec.

A second pass (`sum_partials`, one thread) adds the per-block results deterministically, avoiding
floating-point atomic accumulation order differences.

#### Pattern 3: one block per row (softmax, normalisation)

[`testcases/03_tiny_causal_lm/kernels/attention.py`](../testcases/03_tiny_causal_lm/kernels/attention.py)
(`causal_softmax_rows`) and `embed_norm.py` (`rmsnorm_rows`) show the usual shape: launch one
block per row, let each thread walk the row with `while j < cols: ...; j = j + 32`, then combine
with a shared-memory tree.

#### Pattern 4: sharing a helper between kernel files

```python
# kernels/mathlib.py
from openassembler.pyfront import device, f32, tanh

@device
def gelu_tanh(v: f32) -> f32:
    return 0.5 * v * (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)))
```

```python
# kernels/act.py
from openassembler.pyfront import Array, f32, i32, kernel, ctaid_x, ntid_x, tid_x
from mathlib import gelu_tanh               # resolved statically, never executed

@kernel
def gelu(x: Array(f32), out: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        out[i] = gelu_tanh(x[i])
```

By default the folder of the kernel file (or its enclosing package root) is the import root. Use
`--python-source-root DIR` to choose another one. Helpers must be pure, typed scalar
functions with one terminal `return`.

#### Which numbers to expect (and checking them)

The kernel language is exact for `+ - * /` and `sqrt`; `exp`, `log`, `tanh` and `rsqrt` are fast
approximations (like `__expf`). When you check a kernel against NumPy or PyTorch, use a
relative tolerance of about `1e-5` for exact operations and `1e-3` when `tanh`/`exp` are
involved. `compile --verify` separately proves that the generated SASS is **bit-identical** to
the PTX reference for the same kernel.

### 6B. CUDA C/C++ kernels

```cuda
// kernels/swiglu.cu
extern "C" __global__ void swiglu(float* out, const float* gate, const float* up, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}
```

- `nvcc --ptx` parses the file; OpenAssembler compiles the PTX that comes out. The compiler needs
  `nvcc`; on Modal and SSH hosts with CUDA 12.8 tools that is already there. (On a Mac use
  Colima, see [GETTING_STARTED.md](GETTING_STARTED.md), or build with `--backend modal`.)
- **PyTorch C++ extension `.cu` files work out of the box.** If a `.cu` file includes
  `<torch/extension.h>`, `ATen/...`, `c10/...`, or `pybind11/...`, or defines host wrapper
  functions using `torch::Tensor`, `at::Tensor`, `AT_DISPATCH_*`, `TORCH_CHECK`, `<<<...>>>`, or
  `PYBIND11_MODULE`, OpenAssembler's `cppfront` automatically supplies stub headers and masks the
  host-only blocks in `#if 0 ... #endif` with `#line` directives preserved—never masking
  `__global__` or `__device__` functions. Device syntax/type errors still report exact original
  source line numbers.
- Use `extern "C"` so the kernel keeps the name you wrote (otherwise the name is mangled and you
  need `--kernel MANGLED_NAME`).
- Only `__global__` and `__device__` code is compiled to PTX/SASS. Host wrappers, `main`, CMake,
  and `<<<...>>>` launch sites are not compiled or rewritten; connect kernels to your model with
  `[[model.custom_ops]]` ([6E](#6e-calling-your-kernels-from-the-model)) or run them standalone
  with a launch spec ([Part 7](#part-7-launch-specs-telling-run-how-to-call-a-kernel)).
- Add include folders and flags with `-I DIR` and `--nvcc-flag=-DTILE=32`. Only the PTX subset of
  [KERNELS.md](KERNELS.md#ptx) is supported, and when nvcc emits something outside it the message
  names the PTX line.

**What compiles.** Each construct below was compiled from a one-kernel `.cu` file and checked
on the emulator against the PTX interpreter; the ones used by `testcases/04` also ran on an
A100.

| Compiles | Still rejected |
|---|---|
| `float` arithmetic, `if`/`for`, `__device__` helpers, `template` helpers behind an `extern "C"` wrapper, `#pragma unroll`, `a ? b : c` | `double` arithmetic (`mul.f64`) |
| `expf`, `logf`, `powf`, `erff`, `floorf`/`ceilf`/`roundf`/`truncf`, `fmodf`, `tanhf`, `rsqrtf`, `sqrtf`, `fmaxf`, `__expf`, division | precise `sinf`/`cosf` (their slow path needs constant tables and `double`): use `__sinf`/`__cosf` or `--nvcc-flag=-use_fast_math` |
| `--nvcc-flag=-use_fast_math` (`.ftz`, approximate `sin`/`cos`/division) | `printf` (guard it with `#ifndef OPENASSEMBLER`; OpenAssembler defines `OPENASSEMBLER=1`) |
| `__shfl_down_sync`, `__shfl_xor_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__syncwarp`, `__popc`, `__clz`, `__brev` | `wmma` / tensor-core code written in CUDA C |
| `atomicAdd` (int, float), `atomicMax`, `atomicMin`, `atomicAnd/Or/Xor` | partial-warp masks for shuffles and votes |
| `extern __shared__` (dynamic shared memory; give `smem` at launch), 2-D `__shared__` arrays, `__syncthreads()` | |
| `float4` loads/stores, `gridDim.x` grid-stride loops, 2-D grids and blocks | |
| `__half`/`__nv_bfloat16` loads, stores and conversions, `__hadd`/`__hmul`/`__hfma` (and `half2`), `signed char`/`unsigned char` data | |

### 6C. PTX

A `.ptx` file with an `.entry` is parsed directly. See [KERNELS.md](KERNELS.md#ptx).

### 6D. Kernel naming and uniqueness

Several kernels may live in one file. The same kernel name in two files is allowed, but then a
launch spec step must say which file with `"source": "kernels/a.py"`. The simplest habit is to
keep kernel names unique across the repository.

### 6E. Calling your kernels from the model

If `forward` calls a function that you have a kernel for (or a `torch.autograd.Function` that
wraps a CUDA extension), register it and the model launches your OpenAssembler-compiled kernel:

```python
from openassembler.ops import custom_op

@custom_op("kernels/act.py:bias_gelu",
           args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
def bias_gelu(x, bias):                       # your PyTorch reference (runs on CPU and in eager mode)
    return torch.nn.functional.gelu(x + bias, approximate="tanh")
```

- **What runs where.** In your own training script the function runs the reference, so nothing
  changes for you. During capture it becomes one graph step that launches the kernel. Output
  shapes come from running the reference once on the CPU.
- **Launch.** `block` (default 256), `grid` (default: enough blocks to cover the first output),
  `smem` (dynamic shared memory bytes ≤ 166,912) and `args` are values or functions of the inputs.
  `args` receives the inputs and then the outputs and returns the kernel's arguments in order. Without
  `args`, kernel parameters named like the reference's parameters take those inputs, the remaining
  pointers take the outputs, and integer dimension parameters are inferred automatically from
  input/output shapes: `n`/`numel`/`size`/`count`/`total`/`length`/`num_elements`/`n_elements`/
  `elements`/`num` (total elements, or `out_shape[-1]` when `m` and `k` are also present),
  `rows`/`m` (`prod(in_shape[:-1])`), `cols`/`hidden`/`k` (`in_shape[-1]`), and `seq_len`; anything
  else makes the build ask for `args`.
- **Gradients (single- and multi-output).** By default (`backward="derive"`) OpenAssembler
  differentiates your reference with its own kernels (including multi-output custom ops). To use
  your backward kernel, register it as another custom op that is called as
  `backward(grad_out0, [grad_out1, ...], *inputs)` and returns one gradient (or `None`) per input,
  and pass `backward=that_op`. Add `zero_outputs=True` when the backward kernel accumulates with
  atomics. `backward=None` makes the op inference-only.
- **autograd.Function.** Decorate the class: `MyFn = custom_op("kernels/x.cu:fwd", ...)(MyFn)`.
  If its `forward` calls a GPU-only extension, give `reference=` a CPU PyTorch function.
- **Without importing OpenAssembler** (your training environment may not have it):

  ```python
  try:
      from openassembler.ops import custom_op
  except ImportError:
      def custom_op(*args, **kwargs):
          return lambda function: function
  ```

- **Without editing the model** at all, register it in `openassembler.toml`; `replace` accepts a
  top-level function, a `torch.autograd.Function`, or a class method (`model.py:Class.method`,
  `@staticmethod`, or `@classmethod`), and `args`, `grid`, `block` and `smem` are expressions over
  the reference's parameter names and `out` (or `out0`, `out1`, … for several outputs):

  ```toml
  [[model.custom_ops]]
  replace = "model.py:swiglu"                 # function, Class.method, or autograd.Function
  kernel = "kernels/swiglu.cu:swiglu"
  args = ["gate", "up", "out", "gate.numel()"]
  # optional: grid = "...", block = 256, smem = 0, zero_outputs = false,
  #           reference = "ref.py:swiglu_cpu", backward = "derive" | "none" | "<name of another entry>"
  ```

`--verify` first compares each custom kernel with its own reference on the exact inputs it
received on the A100 (a wrong kernel is reported as `custom_op/<name>`), then checks the whole
model as usual. [`testcases/04_custom_kernels_in_model`](../testcases/04_custom_kernels_in_model/)
has a CUDA C RMSNorm with warp shuffles, a CUDA C softmax with dynamic shared memory, a Python
fused bias-GELU with a backward kernel, and a toml-registered SwiGLU.

---

## Part 7: Launch specs: telling `run` how to call a kernel

A compiled kernel is just machine code; `run` has to know **what memory to give it, how many
threads to start and what arguments to pass**. For a trivial 1-D kernel the built-in default
works (every pointer becomes a 1,048,576-element float buffer, block 256). For everything else
write a **launch spec**: a small JSON file.

```json
{
  "buffers": {
    "x":     {"dtype": "f32", "count": 4096, "init": "random"},
    "bias":  {"dtype": "f32", "count": 128,  "init": "random"},
    "out":   {"dtype": "f32", "count": 4096, "init": "zeros"}
  },
  "steps": [
    {"source": "kernels/activations.py", "kernel": "bias_gelu", "grid": 16, "block": 256,
     "args": [{"buf": "x"}, {"buf": "bias"}, {"buf": "out"}, {"i32": 32}, {"i32": 128}]}
  ],
  "compare": ["out"],
  "reps": 5
}
```

How to write one in four moves:

1. **Buffers.** One entry per array: `dtype` (`f32`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`),
   `count` (number of **elements**, not bytes) and `init`: `"random"`, `"zeros"` or a list of
   numbers (initialises the beginning of the buffer, the rest stays zero). Index/label buffers
   need a list so the values are valid (see `labels` in
   [`02_cnn_image_classifier/launch/inference_tail.json`](../testcases/02_cnn_image_classifier/launch/inference_tail.json)).
2. **Steps.** One entry per launch, in order. `kernel` is the function name; add `source` if the
   name appears in several files. `grid` and `block` are an integer or a list of up to three.
   `smem` is dynamic shared memory in bytes (not needed for `shared_array`).
3. **Arguments.** Exactly the kernel's parameters, **in declaration order**: `{"buf": "name"}`
   for arrays (optionally with a byte `"offset"`), or one typed scalar: `{"i32": 7}`,
   `{"u32": 7}`, `{"f32": 0.5}`, `{"i64": ...}`, `{"bool": true}`.
4. **Geometry.** For an elementwise kernel `block = 256`, `grid = ceil(n / 256)`. For a
   one-block-per-row kernel `grid = rows` and `block` = the size the kernel was written for.

Several steps form a pipeline that runs in order on the same buffers; that is how the
example specs chain 5 kernels together. `compare` lists the buffers to include in the result
check. Details: [COMMANDS.md](COMMANDS.md#describe-an-actual-launch-with---spec).

**Let OpenAssembler write the first draft.** After a build, `openassembler spec` reads a kernel's
signature and writes a spec you then adjust. Pass `--with-reference` (opt-in) to also generate an
editable `reference.py` template next to the spec (existing `reference.py` files are never
overwritten):

```text
spec my_repo --kernel bias_gelu --set rows=32 cols=128 --with-reference -o my_repo/launch/bias_gelu.json
```

Buffers are named after the array parameters, typed from the annotations, sized by the product
of the `--set` integers; output-named arrays (`out`, `result`, …) start at zero and are compared.

**Check the numbers.** Add an independent reference to the spec and `run` compares the kernels'
outputs with it:

```json
  "reference": "reference.py:fused_ops",
  "tolerance": {"rtol": 1e-4, "atol": 1e-5}
```

```python
# launch/reference.py
import numpy as np

def fused_ops(b):                       # b: buffer name -> NumPy array of its initial contents
    v = b["x"].reshape(32, 128) + b["bias"]
    act = 0.5 * v * (1 + np.tanh(0.7978846 * (v + 0.044715 * v ** 3)))
    return {"mixed": b["resid"] + 0.5 * act.reshape(-1)}   # expected final contents
```

`run` rebuilds exactly the inputs the GPU received, calls your function, and reports
`matches reference.py:fused_ops`, or the first index and values that differ.

---

## Part 8: Build, verify and run

### Choose where the work runs

| `--backend` | When | What you need |
|---|---|---|
| `modal` | you have no local NVIDIA GPU (recommended on a Mac) | `pip install modal` (the Homebrew install bundles it) and `modal setup` once |
| `user@host` or an SSH alias | you have an A100 machine | non-interactive SSH; Python 3.12+, CUDA 12.8+ tools to compile, driver + A100 to run, compatible PyTorch and your model's packages for models |
| `local` | you are on a Linux A100 machine | CUDA tools and an A100 |

Set `build_backend = "modal"` in the `[model]` table once; `compile`, `run` and `cnr` then use
it without `--backend`. Modal bills for GPU time; a small model build takes about a minute.

### The steps

Run these inside the `openassembler` shell (or prefix each with `openassembler` in a normal
terminal). `my_repo` is your repository folder; the build writes `my_repo/output/`.

**Step 0: inspect and preflight (free, no GPU).**

```text
inspect my_repo --preflight
cnr my_repo --verify --dry-run
```

`inspect --preflight` shows the discovered model/training contract, kernel candidates, PyTorch C++
extension isolation notes, traps (`ADAM_ZERO_GRAD_BIAS_TRAP`), foreign Triton/Numba warnings,
and hard blockers. With local PyTorch and a complete model contract, preflight uses the same model
factory, sample input generation and capture options as `compile`. It loads the model in a fresh
CPU-only Python process, so package imports from one repository cannot interfere with another
preflight from the interactive shell. A live capture failure prints an `FX error` and exits with
status 1. For machine-readable details, add `--json` and read `preflight.fx_preflight`.

`compile my_repo --dry-run` prints the planned build without uploading the source. Run
`init my_repo` to create an editable config, or preview it with `init my_repo --dry-run`.

**Step 1: one build for everything.**

```text
compile my_repo --backend modal --verify
```

This captures the model (using zero-TOML discovery or your `openassembler.toml`), compiles every
kernel in the repository (custom ops and isolated PyTorch-extension `.cu` kernels included),
checks each kernel's SASS against the PTX interpreter, and runs the model on the A100 against
the CPU PyTorch reference. A zero-TOML build also writes `my_repo/output/inferred-openassembler.toml`
without touching your source tree. Success ends with

```text
native model passed: NVIDIA A100-SXM4-40GB, 3 iteration(s), 156 check(s), execution=direct
```

and a summary `kernels by openassembler: N`, `kernels by ptxas (fallback): 0`.

**Step 2: run.**

```text
run my_repo --backend modal --verify-application
run my_repo --backend modal --spec my_repo/launch/fused_ops.json
```

The first replays the saved model plan on the A100 and re-checks it. The second launches your
kernels from the same build as the spec describes and, if the spec names a `reference`, checks
their outputs. `cnr my_repo --backend modal --verify --spec my_repo/launch/fused_ops.json` does
all of it in one command (pass `--skip-verify-replay` on `cnr --verify` for a model when you do
not need the redundant second-pass replay after compile-time verification already passed).

Useful facts:

- **`run` never compiles.** If you edit a file, compile again.
- To iterate on one kernel file without rebuilding the repository, compile just that file:
  `compile my_repo/kernels/reduce.py --verify --out-dir /tmp/reduce-build`.
- On failure the output folder contains `compile-error.json` with the error, the files that were
  seen and, for a failed verification, every disagreeing check. Nothing is sent anywhere.

### Shortcut for a first look

`cnr` = compile, then run what was just compiled:

```text
cnr my_repo --verify
```

## Part 9: What "verified" does and does not mean

| Check | Proves | Does **not** prove |
|---|---|---|
| Model `--verify` | for the tested synthetic or supplied batches, outputs, parameter gradients, updated weights and optimizer state match a CPU PyTorch run within `rtol`/`atol`; each custom kernel matches its own reference on the inputs it received; all GPU code is OpenAssembler's | behavior on untested data, a different input shape, or longer training |
| Kernel `compile --verify` | the generated SASS gives the same results as the PTX reference interpreter on random inputs (bit for bit; within a few ulps for approximate instructions) | that the kernel computes what **you intended**; this compares two executions of your own program |
| `run --spec` with a `reference` | on the A100, the kernels' outputs match your independent reference within the spec's tolerance | other sizes or inputs than the spec's |
| `run --spec` without a `reference` | the launches complete without a fault and outputs have the requested size; reports timing | numerical correctness |

So give each standalone kernel pipeline a `reference` in its spec (or call the kernel from the
model as a custom op, where the PyTorch reference is checked automatically).

## Part 10: Troubleshooting

### Kernel errors (messages are verbatim from OpenAssembler)

| Message | Cause | Fix |
|---|---|---|
| `warning: k.py: line 5: f uses tid_x() but has no @kernel decorator, so it is not compiled` | missing `@kernel` (or the kernel is nested in another function/class) | decorate a **top-level** function with `@kernel` |
| `warning: … is a Numba kernel (@cuda.jit)` / `… Triton kernel` | a kernel OpenAssembler does not compile | run `openassembler init REPO --scaffold-kernels` to emit starter `@kernel` stubs under `oa_kernels/`, then complete the translation ([6A](#6a-python-kernels)) |
| `parameter 'n' has no type annotation` | a parameter without a type | write `n: i32` |
| `mixed-type operands (f32 vs s32); convert explicitly with float(x), int(x) …` | `a[i] * i` mixes float and int | `a[i] * float(i)` |
| `parameter 's': f16 exists only as an Array element type; pass a scalar as f32` | half-precision scalar parameter | `s: f32` (arrays may be `Array(f16)`) |
| `call to 'helper' is not supported` | calling an ordinary Python function | make it a `@device` function with typed scalar parameters |
| `math.gamma() is not available in kernels (supported: …)` | a `math` function that does not exist in kernels | compose it from the listed functions |
| `unsupported expression: List (lists are not available in kernels; …)` | a list or dict literal | an `Array` parameter or `shared_array` |
| `multi-dimensional index on an array without that many dimensions` | `a[i, j]` on an `Array` | flat indexing `a[i * cols + j]`, a `Buffer(f32, (r, c))` view, or a 2-D `shared_array` |
| `tuple assignment needs a tuple of the same length on the right` | `a, b = f(x)` | `a, b = x, y` only |
| `operator Pow: an integer base needs a constant integer exponent` | `i ** n` with ints and a variable `n` | `float(i) ** n`, or a loop |
| `atomics require global i32/u32 elements (atomic_add also accepts f32)` | atomics on other types or shared memory | 32-bit global arrays |
| `range() step must be a constant int` | `range(0, n, step)` with a variable step | use a `while` loop and add the step yourself |
| `'//' on f32 is not supported …` | float floor division | use `int(x) // int(y)` if that is what you mean |
| `syncthreads() is reached under thread-dependent control flow …` | a barrier inside `if tid_x() < k:` | move `syncthreads()` out of the `if` |
| `local Python helper module not found: numpy` | `import numpy` (or any library) used inside a kernel | kernels cannot call libraries; write the math with the supported operations |
| `printf inside a kernel is not supported by OpenAssembler` (CUDA C) | device `printf` | remove it or wrap it in `#ifndef OPENASSEMBLER … #endif` |
| `unsupported PTX contract …` naming a PTX line (CUDA C) | a construct outside the [CUDA C table](#6b-cuda-cc-kernels) | rewrite that line (e.g. `double` → `float`), or write the kernel in Python |
| Kernel gives wrong numbers only for some sizes | no bounds guard | guard with `if i < n:`; round the grid **up** |
| `run` reports `MISMATCH … values differ from the reference` | the kernel, the spec (sizes, argument order, block size) or the reference is wrong | the message gives the first differing index and both values |

### Model errors

| Message (shortened) | Meaning | Fix |
|---|---|---|
| `…dropout with p>0 in training mode needs a device RNG that matches PyTorch` | training `Dropout(p>0)` with default `dropout = "error"` | set `dropout = "rng"` (Philox-4x32-10 RNG) or `dropout = "eval"` in `[model]` |
| `in-place … is unsupported` | `inplace=True` activation with default `allow_inplace = false` | set `allow_inplace = true` in `[model]` |
| `custom torch.autograd.Function X (called at …): … your backward would be ignored` | an unregistered `autograd.Function` in a training build | register it with `custom_op` ([6E](#6e-calling-your-kernels-from-the-model)), or set `autograd_functions = "differentiate"` if its backward is the true derivative |
| `custom_op X: cannot infer which tensors go to k(…)` / `cannot infer kernel argument '…'` | the kernel's parameters cannot be matched by name/shape | give `args=lambda x, …, out: (…)` (or `args = [...]` in the toml entry) |
| `custom_op X: backward='derive' needs a reference built from operations OpenAssembler supports` | the reference uses an unsupported operation | give a backward custom op, or `backward=None` for inference |
| `…unsupported native model node …` | an operation outside [Part 4C](#c-which-operations-are-supported) | rewrite it with supported operations, or register a custom op |
| `FX capture failed at …: symbolically traced variables cannot be used as inputs to control flow` | `if`/`while` on a runtime tensor value | `torch.where`, or remove the data-dependent branch |
| `a tensor created in forward (…) used in arithmetic must be FP32 or Boolean` | e.g. `torch.arange(n)` (int64) used directly in FP32 arithmetic (int64 constants work for embeddings/indexing) | pass `dtype=torch.float32` or cast with `.float()` |
| `native model factories and capture must run on CPU; GPU work starts in the OA runtime` | `.cuda()` in the factory | build on CPU |
| `model factory must create FP32 CPU parameters` | half/bfloat16/float64 CPU parameters under default `prepare = "strict"` | build in float32, or set `prepare = "auto_cpu_fp32"` in `[model]` |
| `training requires a single model output or output_key/output_index selection` | model returns a dict or multi-tensor tuple in training without a selector | set `output_key = "logits"` or `output_index = 0` in `[model]` |
| `cannot infer one model and its exact FP32 input shapes; use --entrypoint FILE:FACTORY and --input-shapes …` | several models or ambiguous/missing shapes | run `inspect --preflight`, pass `--entrypoint FILE:FACTORY --input-shapes '[[...]]'`, or run `init` |
| `ModuleNotFoundError: …` in the build log | a package the import scan could not see (dynamic import), or an SSH host without it | add it to `requirements` in `[model]`, or install it on your host |
| `nothing to compile in …` | neither a model nor a kernel was found | run `inspect --json`; check `.gitignore` and the folder names in [Part 3](#how-openassembler-decides-which-files-to-look-at) |

### Why did verification fail?

A failed model verification prints the disagreeing tensors, custom ops first, with a hint, and
saves every failed check (with the first mismatching element and rows) in
`output/compile-error.json`:

```text
error: native model verification failed: 27 of 96 checks disagree with the CPU PyTorch reference (14 distinct tensors)
  step 0: custom_op/Scale: 765 of 768 elements, max |diff| 0.00424
  step 0: output/head: 56 of 96 elements, max |diff| 0.000139
hint: custom_op kernel Scale differs from its own PyTorch reference on the same inputs: fix the kernel ...
```

Typical causes, most common first:

1. **A custom kernel that does not match its reference** (`custom_op/<name>` is listed): wrong
   `args` order, `grid`/`block` that do not cover the data, a block-size assumption.
2. **A parameter whose true gradient is zero, trained with Adam/AdamW** (only `parameter/` and
   `optimizer/` checks fail): a key bias in attention, a bias right before a normalization layer.
   Verification automatically applies an exact propagated Adam zero-gradient rounding bound to
   elements in the zero-gradient noise floor (logged as `adam_zero_grad_conditioned`), while
   keeping strict `rtol`/`atol` on all outputs, gradients, moments, and real-gradient elements.
   If a borderline parameter still disagrees, remove that bias (`bias=False`), widen `atol`, or
   use SGD.
3. **A custom `autograd.Function` or backward kernel whose backward is not the derivative of its
   forward** (gradients fail).
4. **A learning rate so large that 3–8 steps leave the numerically stable range.**
5. **`rtol`/`atol` tighter than FP32 accumulation order allows** for long reductions: loosen
   them slightly (e.g. `rtol = 1e-3`).

## Part 11: The example repositories

All live in [`testcases/`](../testcases/) and were built with `--backend modal` on an A100.
`testcases/run_all.sh` repeats the steps of [Part 8](#part-8-build-verify-and-run) for each.

| Folder | The model | Training setup | Kernels |
|---|---|---|---|
| [`01_tabular_residual_regressor`](../testcases/01_tabular_residual_regressor/) | residual MLP, LayerNorm + tanh-GELU | MSE, SGD with momentum, cosine schedule with warmup | standalone pipeline `bias_gelu` → `residual_add_scale` → `sgd_momentum` → `mse_partial` → `sum_partials`, checked against a NumPy reference |
| [`02_cnn_image_classifier`](../testcases/02_cnn_image_classifier/) | two Conv2d + MaxPool blocks, global average pool | cross-entropy, AdamW | standalone `depthwise_conv3x3`, `channel_affine_relu`, `global_avg_pool`, `softmax_xent_rows`, `argmax_rows` |
| [`03_tiny_causal_lm`](../testcases/03_tiny_causal_lm/) | 2-layer decoder, causal attention | next-token cross-entropy, AdamW | standalone `embedding_gather`, `rmsnorm_rows`, `rope_apply`, `causal_softmax_rows`, CUDA C `swiglu.cu` |
| [`04_custom_kernels_in_model`](../testcases/04_custom_kernels_in_model/) | MLP whose `forward` calls four custom kernels | MSE, SGD with momentum | **called from the model**: CUDA C RMSNorm (warp shuffles), CUDA C softmax (`extern __shared__`), Python bias-GELU with a backward kernel, toml-registered CUDA C SwiGLU |
| [`05_layers_and_masks`](../testcases/05_layers_and_masks/) | unmodified model with Conv1d, depthwise Conv2d, GroupNorm, BatchNorm, InstanceNorm, RMSNorm, `where`, `masked_fill(-inf)`, `sin`/`cos` | MSE, SGD with momentum, Boolean mask input | none |

Each model passed its A100 `compile --verify` and `run --verify-application` checks (`testcases/01..05`);
every kernel was compiled by OpenAssembler with zero ptxas fallbacks.

For zero-TOML, unmodified PyTorch / CUDA-extension repositories, see the five corpus repos in
[`compiler_exp/repo_adaptation/corpus/`](../compiler_exp/repo_adaptation/corpus/) (`nanogpt_tiny`,
`resnet_tiny`, `mha_gqa_transformer`, `hf_style_model`, `custom_ext_repo`)—all five plus a
`DataLoader` + `clip_grad_norm_` trainer pass end-to-end `compile --verify` and
`run --verify-application` on A100 with zero `openassembler.toml` and zero source edits.
[Reproduction steps](../compiler_exp/repo_adaptation/README.md)

## Part 12: Quick reference

**The default workflow (zero edits)**

1. `inspect REPO --preflight` — static discovery, traps (`ADAM_ZERO_GRAD_BIAS_TRAP`), blockers, and optional local CPU FX check (free).
2. `compile REPO --backend modal --verify` — captures the model, compiles every kernel (incl. auto-isolated PyTorch `.cu` extensions), verifies on A100, and writes `output/inferred-openassembler.toml`.
3. `run REPO --backend modal --verify-application` — replays the saved bundle on A100.

**Optional overrides (only when needed)**

- `init REPO [--backend modal]` — writes a minimal editable `openassembler.toml` (add `--scaffold-kernels` to create starter `@kernel` stubs for Triton/Numba kernels under `oa_kernels/`).
- Partial `openassembler.toml` (e.g. just `[[model.custom_ops]]` or `[model]\nsteps = 8`) auto-completes missing fields from discovery; one-off CLI overrides work on `compile`/`cnr` (`--train`/`--infer`, `--loss`, `--optimizer`, `--lr`, `--steps`, `--clip-grad-norm`, `--dropout`, `--allow-inplace`, `--prepare`, `--autograd-functions`, `--entrypoint`, `--input-shapes`).
- `[model]` fields in `openassembler.toml`: `entrypoint`, `factory`, `factory_config`, `input_shapes`/`input_dtypes`/`input_ranges`, `mode`, `loss` (`ignore_index`, `label_smoothing`), `output_key`/`output_index`, `dropout = "rng"|"eval"`, `allow_inplace = true`, `prepare = "auto_cpu_fp32"`, `autograd_functions = "differentiate"`, `optimizer`, `clip_grad_norm`, `lr_schedule`, `[[model.custom_ops]]` (full reference: [MODELS.md](MODELS.md#configuration)).
- Custom kernels: **top-level `@kernel` functions** in `.py`, `__global__` in `.cu`/`.cpp` with `extern "C"` (PyTorch extension host blocks isolated automatically; `.cuh` requires direct `__global__`), or `.ptx`; not in `build`/`dist`/`output`; not Git-ignored.
- Launch specs (`launch/*.json`, optional `reference` via `spec --with-reference`) for standalone kernel pipelines.
- `.gitignore` contains `output/`.

**The commands**

```text
inspect REPO --preflight [--discovery-assistant local|hybrid]  # discovery, traps, blockers (free)
init REPO [--dry-run] [--discovery-assistant local|hybrid] [--scaffold-kernels]
compile REPO --backend modal --verify [--progress auto|rich|plain|quiet]
run REPO --backend modal --verify-application                  # replay the saved model on A100
run REPO --backend modal --spec REPO/launch/X.json             # run standalone kernels (+ check reference)
spec REPO --kernel K --set n=4096 --with-reference -o REPO/launch/K.json
cnr REPO --backend modal --verify [--discovery-assistant local|hybrid] [--skip-verify-replay]
... --dry-run                                                  # plan only, nothing built or uploaded
```

**Where to read more**

[MODELS.md](MODELS.md) (every model option) ·
[KERNELS.md](KERNELS.md) (the kernel languages) ·
[COMMANDS.md](COMMANDS.md) (every flag) ·
[STATUS.md](STATUS.md) (what is and is not supported today) ·
[GETTING_STARTED.md](GETTING_STARTED.md) (install, backends, macOS notes)
