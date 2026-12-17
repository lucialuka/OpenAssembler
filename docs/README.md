# OpenAssembler Documentation

OpenAssembler compiles PyTorch model graphs and bounded GPU kernels (typed Python `@kernel`, CUDA C/C++, and PTX) directly to native **NVIDIA A100 (`SM80`) SASS and cubins**, with zero Triton, Inductor, `ptxas`, or cuBLAS fallback in the production route.

---

## Choose your path

### Start & overview

| Page | Purpose |
|---|---|
| [STATUS.md](STATUS.md) | Live headline table (`openassembler status`), test/sanitizer gates, and `G01`–`G59` gap register |
| [RELEASE_NOTES.md](RELEASE_NOTES.md) | `v1.0.0` release highlights, new operators/discovery UX, and verification summary |
| [GETTING_STARTED.md](guides/GETTING_STARTED.md) | Install (Homebrew / `update`), backends (`modal`, SSH, `local`, Colima), first kernel & model, troubleshooting |

### ML scientists & model engineers

| Page | Purpose |
|---|---|
| [ML_REPO_GUIDE.md](guides/ML_REPO_GUIDE.md) | End-to-end engineer playbook: preflight, overrides, `--example-batch`, `@kernel`/`custom_op`, verification, troubleshooting |
| [ML_REPO_AGENT_PROMPT.md](guides/ML_REPO_AGENT_PROMPT.md) | Copy-paste short & full prompts for AI coding agents adapting ML repositories |
| [DISCOVERY_HARNESS.md](guides/DISCOVERY_HARNESS.md) | Live CLI stage UI (`--progress`) and compiler-grounded assisted discovery (`local`, `ollama`, `nemotron`, `hybrid`) |
| [MODELS.md](reference/MODELS.md) | Authoritative PyTorch model reference: discovery, `[model]` TOML schema, ops matrix, precision modes, CUDA graphs & API |
| Example repositories | [`testcases/`](../testcases/) (`01`–`10`) · [`compiler_exp/repo_adaptation/corpus/`](../compiler_exp/repo_adaptation/corpus/) |

### Kernel authors & CLI reference

| Page | Purpose |
|---|---|
| [KERNELS.md](reference/KERNELS.md) | Typed Python `@kernel`/`@device`, PTX subset, CUDA C/C++ (incl. PyTorch `.cu` isolation), `gemm`, `rowwise`, `fastmm` |
| [COMMANDS.md](reference/COMMANDS.md) | Complete CLI subcommand, flag, launch spec (`--spec`), and exit-code reference (checked by `tools/check_docs.py`) |

### Compiler internals, hardware & research

| Page | Purpose |
|---|---|
| [ARCHITECTURE.md](architecture/ARCHITECTURE.md) | End-to-end compiler & runtime internals (frontends → middle backend → 128-bit SM80 ISA → ELF container → driver runtime) |
| [SM80_NOTES.md](architecture/SM80_NOTES.md) | Black-box A100 microarchitecture, 128-bit word, latencies, `HMMA` numerics, NCU profiles, hardware hazards |
| [BENCHMARKS.md](research/BENCHMARKS.md) | Consolidated A100 (`SM80`) benchmark and parity tables across whole models, attention, shortlists, indexing, and precision modes |
| [RESEARCH.md](research/RESEARCH.md) | Experimental campaign synthesis and complete 82-idea outcome ledger |
| [Interactive Explorer](research/openassembler_explorer.html) | Browser-based interactive explorer of compiler stages, benchmarks, SM80 hardware notes, and documentation |
| [DEVELOPMENT.md](architecture/DEVELOPMENT.md) | Contributor setup (`.venv`/`.env`), test suites, compiler/claim rules, doc ownership, and Homebrew release automation |

---

## System architecture & verification contracts

OpenAssembler enforces **explicit bounded contracts** with **100% OA-owned SASS execution**:

- **Zero vendor GPU fallback:** Unsupported PyTorch ops, dynamic control flow, or unmodeled PTX forms fail loudly with exact source locations (`<file>:<line>`).
- **Fixed-shape specialization:** Every compiled model plan specializes to exact input shapes so buffer layouts, storage reuse, and kernel schedules remain deterministic.
- **Minimal NVIDIA tool usage:** `nvcc` parses CUDA C/C++ into PTX, `ptxas` builds a donor ELF container whose `.text` sections are overwritten by OpenAssembler (`native_ownership.py`), and `nvdisasm` emits human-readable SASS listings.

```mermaid
flowchart LR
  subgraph K["Standalone Kernel Route"]
    PY["Python @kernel"] --> PTX["PTX Module"]
    CU["CUDA C/C++ (.cu/.cpp)"] -->|"nvcc --ptx"| PTX
    PTXIN[".ptx Source"] --> PTX
  end

  subgraph M["PyTorch Model Route"]
    REPO["Model + train.py"] -->|"Static / Assisted Discovery"| CFG["Contract / openassembler.toml"]
    CFG -->|"Meta FX Capture (CPU)"| AD["Graph Autodiff + Loss + Optim"]
    AD -->|"Model Kernel Recipes"| PTX
  end

  PTX --> BACK["SM80 Backend (RA · Spill · Sched · Tensor)"]
  BACK --> ENC["128-bit Encoder + ELF Container Splice"]
  ENC --> CUBIN["OA-owned .cubin + .sass + manifest"]
  CUBIN --> RUN["CUDA Driver Runtime (Local · SSH · Modal)"]
```

| Check | What it verifies | What it does **not** establish |
|---|---|---|
| `inspect REPO --preflight` | Static model/kernel discovery, common traps (`ADAM_ZERO_GRAD_BIAS_TRAP`), blockers, and optional CPU FX trace | Hardware numerics or runtime speed |
| Standalone `compile --verify` | OA-encoded SASS vs PTX reference interpreter on generated inputs (`0xdeadbeef` register poisoning & `0xa5` buffer canaries) | Intended mathematical algorithm or hardware convergence hazards |
| Model `compile --verify` | Outputs, loss, gradients, weights, optimizer state, running buffers, and custom ops vs CPU PyTorch for tested batches/steps | Unseen shapes, long-horizon training, or real dataset generalization |
| `run --spec` + `reference` | Actual A100 GPU outputs against an independent reference (e.g., NumPy) within spec tolerance | Correctness outside the spec's shapes/inputs |
| Performance benchmarks | Paired A100 timings under stated precision & step boundaries | Universal speedups across unmeasured shapes or other GPUs |

---

## Evidence & experiment directories

- [docs/evidence/](evidence/) retains hardware measurement records, including SHA-256-indexed SM80 encoding artifacts (`a100-mma/encoding/`), corrected 42-pair RAW latency sweeps (`a100-latency/`), and baseline operator studies.
- [`exp/`](../exp/) and [`compiler_exp/`](../compiler_exp/) hold isolated experiment drivers and raw logs (never imported by production compiler modules).
