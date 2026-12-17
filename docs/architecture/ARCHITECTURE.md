# Compiler & runtime architecture

OpenAssembler comprises two frontends—**standalone kernels** (`pyfront/`, `cppfront.py`, `ptx/`) and **PyTorch models** (`modelfront/`)—converging on a shared **SM80 native backend** (`backend/`, `opt/`), **128-bit SASS encoder** (`isa/`), **CUDA ELF container splicer** (`container/`), **functional emulator** (`emu/`), and **CUDA driver runtime** (`gpu/`, `runner.py`, `modelfront/runtime.py`).

NVIDIA tools play strictly bounded roles: `nvcc` parses CUDA C/C++ into PTX, `ptxas` builds a donor ELF cubin whose `.text` sections OpenAssembler overwrites (`native_ownership.py` proves every executable section is OA-owned), and `nvdisasm` prints SASS listings.

---

## 1. End-to-end compilation & execution flow

<p align="center"><img src="../../figs/OA_arch1.png" alt="OpenAssembler compiler pipeline" width="760"></p>

---

## 2. Frontends & static discovery

### Repository discovery & project orchestration
- **`openassembler/project.py` & `repository.py`**: Walks repositories via `git ls-files` (or filesystem walk outside Git), ignoring dotfiles, `.gitignore`d files, symlinks, and `build`/`dist`/`output`/`.venv`/cache folders. Classifies `.ptx` (requires `.entry`), `.py` (requires top-level `@kernel` via AST), `.cuh` (direct `__global__`), and `.cu/.cpp/.cc/.cxx/.c` (`__global__` directly or within bounded local header closures up to 128 files / 8 MiB). Coordinates parallel source builds (`OPENASSEMBLER_BUILD_JOBS`, default `4`, max `8`), writer locks (`fcntl.flock`), atomic writes, and `manifest.json` (schema `1`).
- **`openassembler/compilation_database.py`**: Statically parses `compile_commands.json` (including `@response` / `-optf` files), extracts `-I` / `-D` flags and `-M` header dependencies without executing arbitrary build scripts, and enforces SM80 targets.
- **`openassembler/diagnostics.py`**: Powers `inspect --preflight` (static AST + optional local CPU FX preflight) and writes structured `compile-error.json` failure reports.

For a complete model contract, `inspect --preflight` starts the same fresh CPU-only Python worker that imports the model for compilation using the configured factory, input dtypes, shapes, and graph options, keeping package imports isolated across inspection and builds ([CLI reference](../reference/COMMANDS.md#inspect-static-repository-coverage-and-preflight), [Coverage gates](../STATUS.md#what-needs-to-close-for-sm80-repository-use)).

### Assisted discovery harness & live stage pipeline

When zero-TOML static discovery (`modelfront/discovery.py`) cannot uniquely establish a `[model]` contract, opt-in `--discovery-assistant {local,nemotron,ollama,hybrid}` invokes a pure-stdlib compiler-grounded CEGIS pipeline strictly at the frontend contract boundary—with **zero impact on SM80 code generation, ELF cubins, or CUDA runtime hot paths** (see [DISCOVERY_HARNESS.md](../guides/DISCOVERY_HARNESS.md)):

```text
  Repository source tree
          │
          ▼
  [1] Deterministic Discovery (modelfront/discovery.py)
          │  ready ──────────────────────────────────────────────────────┐
          │  incomplete + --discovery-assistant {local,nemotron,ollama,hybrid}
          ▼                                                              │
  [2] AST Context Compiler (modelfront/discovery_context.py)             │
      • Pure stdlib static AST (zero user code execution)                │
      • Secret/binary/symlink filter; repo map + symbol/config/op index  │
      • Head + Tail + Symbol-Span excerpts (up to 12 .py files × 10 KB)  │
          │                                                              │
          ├──────────────────────────┐                                   │
          ▼ (local / hybrid first)   ▼ (nemotron / hybrid escalation)    │
  [3a] Method 1: Local ML/RL     [3b] Method 2: NVIDIA Nemotron / Ollama │
       Policy (discovery_policy)      (33-field allowlist, <think>/fence │
       • 20 AST/config features        parser, client-only API key)      │
       • Calibrated sigmoid +             ▲                              │
         abstention (0.62 / 0.12)         │ counterexample (≤3 rounds)   │
          │                               │                              │
          └──────────────┬────────────────┘                              │
                         ▼                                               │
  [4] 3-Gate CEGIS Verification (modelfront/discovery_harness.py)        │
      • Gate 1 — Static & Security: 33-field allowlist + AST symbols     │
      • Gate 2 — Config Schema: shapes ≤ 2^28, f32/i64/bool, custom_ops  │
      • Memory Guard — OPENASSEMBLER_PREFLIGHT_MAX_PARAMS (150M params)  │
      • Gate 3 — Isolated CPU FX Preflight (fresh worker subprocess)     │
          │                                                              │
          ├──► fail → Deterministic Micro-Repair (≤4 fixes/round)        │
          │           └─► still failing → CEGIS round or fail-closed     │
          │  verified (cached in ~/.cache/openassembler/discovery)       │
          ▼                                                              ▼
  [5] Native SM80 Model Compilation (modelfront/graph.py → backend/ → runtime.py)
```

- **Module boundaries**:
  - `openassembler/modelfront/discovery_context.py`: pure-stdlib repository mapper, constant/tuple/dataclass/YAML/JSON/custom-op extractor, and symbol-preserving excerpt slicer.
  - `openassembler/modelfront/discovery_policy.py` & `discovery_policy.json`: Method 1 offline candidate synthesizer and calibrated linear/sigmoid policy trained on a strictly disjoint synthetic corpus (`compiler_exp/discovery_harness/train_policy.py`; production never imports `compiler_exp/`).
  - `openassembler/modelfront/discovery_harness.py` (with `discovery_assistant.py` compatibility facade): enforces Gates 1–3, deterministic `micro_repair`, bounded multi-round CEGIS, and content-addressed caching (`OPENASSEMBLER_DISCOVERY_CACHE`).
- **Live stage progress & worker streaming (`openassembler/ui/progress.py`)**:
  - `StageTracker` renders compilation stages strictly to `sys.stderr` across `auto`/`rich` (animated Braille spinner, elapsed times, `└─` sub-details, progress bar, `atexit`-protected cursor restore), `plain` (zero-ANSI/CR lines for pipes, CI, `NO_COLOR`, `TERM=dumb`), and `quiet`.
  - Local, SSH (`transport.py`), and Modal (`frontend.py`) build workers emit compact `@@OA_STAGE@@ {"id":...,"label":...,"state":...,"detail":...,"ms":...}` JSON lines via `emit_worker_stage()` in `modelfront/worker.py`.

### Kernel frontends (`pyfront/`, `cppfront.py`, `ptx/`)
- **`openassembler/pyfront/`**: Statically compiles top-level `@kernel` and pure `@device` functions from Python ASTs without importing or executing user modules (`SourceGraph` resolves cross-file local helpers up to `64` files / `8 MiB`, import depth `32`). Enforces typed scalars, checked multi-D `Buffer` views, `Array(...)` storage (`f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `bool`, `f32`), static `syncthreads()` divergence checks (`_BarrierCheck`), Python floor `//`/`%`, and lowers directly to PTX.
- **`openassembler/cppfront.py`**: Invokes `nvcc --ptx -x cu -arch=sm_80 -DOPENASSEMBLER=1`. When a `.cu` file uses PyTorch C++ extensions (`torch/extension.h`, `ATen/`, `c10/`, `pybind11/`, `AT_DISPATCH_*`, `TORCH_CHECK`, `<<<...>>>`, `PYBIND11_MODULE`), injects `14` `PYTORCH_STUB_HEADERS` and wraps host-only blocks in `#if 0 ... #endif` with `#line` preserved. Refuses `vprintf` in emitted PTX.
- **`openassembler/ptx/`**: Parses PTX `.entry`/`.func` modules, links scalar `--device-library` sources (up to `64` files), inlines non-recursive scalar `.func` calls (depth `<= 32`, params `<= 32`, `<= 100,000` statements), and provides the reference PTX interpreter (`51` lane ops, `7` warp ops, `6` nop ops, plus `bra`/`brx`/`ret`/`exit`/`trap`).

---

## 3. Middle & lowering backend (`backend/`, `opt/`)

`openassembler/build.py` (`generate()`) routes each PTX kernel to either the **scalar backend** or **tensor backend** (`backend/tensor.py:needs_tensor()`):

### Scalar pipeline (`opt_level`: `safe` | `mined` | `sched` | `opt`)
1. **Admission & Loop Unrolling (`contracts.py`, `unroll.py`)**: `validate_scalar()` enforces the ~160+ admitted `(opcode, modifiers, arity)` contracts. Under `opt_level="opt"`, `unroll_loops()` unrolls counted `do-while` PTX loops 4×.
2. **Instruction Selection (`ra.py`, `opt/divconst.py`, `fragments.py`)**:
   - Lowers PTX ops to virtual-register `Op` templates (`V` 32-bit GPR, `PV` predicate, `C` `c[0x0]` constant bank, `I` 32-bit immediate), fusing `mul.wide + add.64` into `IMAD.WIDE` and mapping special registers via `S2R` / `c[0x0]`.
   - Immediate 32-bit integer `/` and `%` lower via `opt/divconst.py` (`IMAD.HI`/`IADD3`/`SHF`/`LEA`), formally proved with Z3 and exhaustively verified across all $2^{32}$ inputs for 66 `(op, type, divisor)` cases.
   - Exceptional FP32/math ops (`cos`/`sin`/`ex2`/`lg2`/`rcp`/`rsqrt`/`sqrt`/`tanh`, `div`, rounding `cvt`) lower via `backend/ptxas_fragments.json` (**65** CUDA 12.8 SM80 PTX ops decomposed into **24** whitelisted SASS opcodes).
3. **DCE, Coalescing & Liveness (`ra.py`)**: Eliminates unused pure definitions (`dce()`), coalesces plain `MOV` copies via alignment-aware union-find (`coalesce()`), and runs backward CFG liveness (`cfg_liveness()`).
4. **Register Allocation & Bounded Spilling (`ra.py`, `spill.py`, `pressure.py`, `storage.py`)**:
   - `allocate()` assigns `R0..R249` (reserving `R1` for stack pointer `c[0x0][0x28]` and `UR4` for global pointer descriptor `c[0x0][0x118]`) with natural vector alignment (`.64`, `.128`, `v2`, `v4`), and allocates `P0..P6` (`PT=7`).
   - On overflow, `spill.py:allocate_kernel()` retries with pressure-reducing scheduling (`pressure.schedule()`), then spills live intervals into a per-thread local stack frame (`LDL`/`STL` up to `256` slots / `65,536` bytes).
5. **Scheduling, Scoreboards & Convergence (`sched.py`, `compile.py`, `naive.py`)**:
   - Under `sched`/`opt`, `sched.list_schedule()` reorders within basic blocks using measured A100 pipe latencies (`hw_latency()`, `VAR_LAT`, `PRED_TO_GUARD = 13`) while preserving `ORDERED` memory/sync edges.
   - `compile.schedule()` assigns 6 hardware scoreboards (`0..5`; `7` = none) across 14 async `MEM_ASYNC` / variable-latency ops with WAR (`rbar`) protection, enforces mined stall distances (`4` same-pipe, `5` cross-pipe, `13` pred→guard, `6` `LDS/STS`→`BAR`), keeps `cvt.f32.f16` (`HADD2.F32`) as fixed 5-cycle latency (`var_lat=False`), and wraps divergent/loop-phase barrier regions in `BSSY`/`BSYNC` (`_converge_cta_phases()`).

### Tensor pipeline (`backend/tensor.py`)
Triggered for PTX containing `mma.sync`, `ldmatrix`, or `cp.async`:
- `TensorSelector` lowers fragment loads, async copies, and `HMMA.16816.F32.{F16,BF16}` / dense `TF32` accumulations with `loop_carried_registers()`, aligned 4-register `HMMA` accumulator quads, and `LDSM.M88.4` register quads.
- `tensor_schedule()` reserves `SB0` exclusively for `LDGDEPBAR` / `DEPBAR.LE`, cycles `SB1..5` for `LDG`/`LDSM`, tracks `LDSM` address WAR edges (`pending_r`), pads `HMMA` issue distance to `8` cycles with `15`-cycle `NOP` epoch drains, and sets operand `.reuse` hints on consecutive `HMMA`s.

---

## 4. SM80 encoder, ELF container & emulator (`isa/`, `container/`, `emu/`)

- **128-bit Encoder (`isa/word.py`, `isa/encode.py`, `backend/tensor_encoding.py`)**:
  - `word.py` packs control fields (`stall` 105–108, active-low `yield_` 109, `wbar` 110–112, `rbar` 113–115, `wait` 116–121, `reuse` 122–125) and validates `yield_ or 1 <= stall <= 11`.
  - `Encoder("sm_80")` learns **627 templates across 86 base mnemonics** from `corpus/sm_80/pairs.jsonl` (13,800 instructions) and `specs/sm_80/`, failing closed on any out-of-range field.
  - `TensorEncoder` bundles **54** SM80 tensor templates plus manual encoders for `LDGSTS.E.BYPASS.128` and `DEPBAR.LE SB0, k` (hashing `docs/evidence/a100-mma/encoding/*.json` provenance in `EVIDENCE`).
- **ELF64 Cubin Splicing (`container/elf.py`, `cubin.py`, `nvinfo.py`, `native_ownership.py`)**:
  - Parses CUDA ELF64 (`EM_CUDA=190`) supporting both CUDA ≤ 12.x (`e_ident[8] <= 7`: SM in `e_flags & 0xFF`) and **CUDA 13.0+ ABI v8** (`e_ident[8] >= 8`: SM in `(e_flags >> 8) & 0xFF`).
  - Replaces `.text.<kernel>`, updates `sh_info >> 24` register counts (`required_regcount = max(16, hi + 3)`), updates `.nv.info` (`14` `EIATTR` codes), retires stale helper symbols/relocs, and records SHA-256 ownership hashes in `manifest.json`.
- **Verification & Emulation (`emu/`, `verify.py`)**:
  - `emu/machine.py` simulates multi-warp CTAs with lowest-PC scheduling and `BAR.SYNC`; `emu/fp.py` uses Python `Fraction` for exact IEEE-754 arithmetic; `emu/ops.py` implements 76 ALU/mem + 10 warp + 8 ctrl + 15 sync/nop handlers; `emu/tensor.py` implements the nominal-exponent 24-bit RZ `HMMA`/`IMMA`/`DMMA` model with SM80 `>= 2^128 -> ±inf` saturation.
  - `verify.py` compares SASS emulation against `ptx.Interp`, injecting `0xdeadbeef` register poisoning before execution and 64-byte `0xa5` guard canaries around every device buffer.

---

## 5. PyTorch model compiler & native runtime (`modelfront/`, `ops.py`)

| Module(s) | Responsibility |
|---|---|
| `discovery.py`, `discovery_context.py`, `discovery_policy.py`, `discovery_harness.py`, `frontend.py`, `example_batches.py` | Static AST discovery, assisted discovery harness (`local` ML/RL policy, `nemotron` CEGIS, `ollama`, `hybrid`), 3-gate isolated CPU FX verification + memory guard, partial TOML completion, worker package scanning, live `@@OA_STAGE@@` progress streaming, and `--example-batch` archives |
| `graph.py`, `einsum.py` | Meta-backed `OAFxTracer`, static rank `0–8` `torch.einsum` lowering, symbolic reverse-mode `_differentiate`, `allow_inplace` SSA lowering, loss/training graph assembly |
| `custom.py`, `custom_runtime.py`, `registry.py`, `ops.py` | `@custom_op` and `[[model.custom_ops]]` dispatch (functions, `Class.method`, `autograd.Function`), automatic shape/size arg binding, single/multi-output `derive` or custom backward kernels |
| `kernels*.py`, `kernels_decode_attention.py`, `kernels_batched.py`, `kernels_conv.py`, `kernels_ragged.py`, `kernels_optimizer.py` | Shape-general FP32 register-tiled GEMM, grouped/depthwise/transposed conv + split-K gradients, deterministic reductions & `argmax`/`argmin`, `gather`/`index_select`/shortlist projection+SGD fusion, fused short-query decode attention, wide-row softmax/LayerNorm/CE, BatchNorm running state, Philox dropout RNG, pure-OA `clip_grad_norm`, SGD/Adam/AdamW/AMSGrad |
| `kernels_tensor*.py`, `tensor_epilogue.py`, `tensor_projection.py`, `tensor_schedule.py`, `kernels_training.py` | FP16, BF16 (`bf16_rne_f32_accum`), and compensated TF32 (`tf32x3_f32_accum`) matrix recipes |
| `optimization.py`, `optimization_attention.py`, `model_cache.py` | `storage_views` zero-copy reshape elimination, exact-size liveness buffer reuse (`reuse_storage`), compact/fused attention optimization, content-addressed bundle cache |
| `runtime.py`, `replay.py`, `profiling.py` | Direct `ctypes` CUDA driver launcher (`4,096`-entry parameter-block cache), automatic per-phase CUDA graphs patching scalars via `cuGraphExecKernelNodeSetParams`, `_fast_forward`, on-device `_STATUS_OPS` index/label checks, `TrainingReplay`, Kineto `audit_trace` |
| `autograd.py`, `checkpoint.py`, `decode.py`, `reference.py`, `worker.py`, `modal_app.py` | Python API (`compile_model`, `load_model`, `export_model`), program-checked checkpoints, bounded KV `DecodeSession`, CPU reference (`--verify`), and Modal/local worker execution |

---

## 6. Specialized generators, transport & assets

- **Tuned generators (`gemm*.py`, `rowwise*.py`, `kernels/`)**: `gemm` (`sm80_gemm_dispatch.json`: `44` exact contracts — `36` tuned + `8` baseline across `14` policies, plus `--autotune local|modal`), `rowwise` (`sm80_rowwise_dispatch.json`: `5` measured CTA contracts), and `fastmm/` (`96` schemes in `specs/fastmm/schemes.json.gz` + Strassen/naive research plans).
- **Execution & remote transport (`runner.py`, `transport.py`, `remote_build.py`, `build_modal.py`, `gpu/`)**: `gpu/cuda_driver.py` binds `libcuda.so.1` via `ctypes`, `gpu/batch.py` isolates faults in a worker subprocess, `remote_build.py` bundles up to `256 MiB` / `20,000` files for SSH or Modal (`nvidia/cuda:12.8.1-devel-ubuntu22.04`).
- **Retired archive (`torchfront/`)**: Historical Inductor/Triton archive helpers; disabled in `cli.py` and `repository.py` with no active execution entrypoints.
- **Data & environment (`specs/`, `corpus/`, `env/`, `tools/`, `exp/`, `compiler_exp/`)**: `specs/sm_80/` and `corpus/sm_80/` store mined encoding templates, 541 probe files, and `hw_latency.json` (43 measured A100 latencies); `env/cuda.sh` & `env/fetch_cuda.sh` provision CUDA 12.8 tools; `exp/` and `compiler_exp/` are isolated research workspaces never imported by production code.

---

## 7. Dependencies & platform support

| Task | Needs | GPU |
|---|---|---|
| Install, inspect, dry run | Python 3.12+ (Homebrew bundles it) | No |
| Compile PTX or typed Python `@kernel` | `ptxas`, `nvdisasm` (CUDA 12.8 locally/Colima, or Modal/SSH) | No |
| Compile CUDA C/C++ | Also `nvcc` and a compatible host compiler (`--backend modal` provides them) | No |
| Capture a PyTorch model | CPU PyTorch (`2.7.1` on Modal worker; compatible version locally/SSH) | No |
| Execute cubins / `--verify` models on GPU | Linux, NVIDIA driver, A100 (`SM80`) — local, SSH, or `--backend modal` | Yes |

On macOS, `openassembler-fetch-cuda` / `openassembler-cuda` run CUDA tools inside a Colima Linux VM for compilation; cubin execution runs on Linux via `--backend modal` or SSH. See [SM80_NOTES.md](SM80_NOTES.md) for hardware and microarchitectural details.
