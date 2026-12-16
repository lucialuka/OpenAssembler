# OpenAssembler technical map

A concise conceptual guide to what OpenAssembler owns, how its compilation routes fit together, what each verification flag proves, and where each canonical reference lives.

## Core design principle: bounded contracts, full native ownership

OpenAssembler is a contract-based compiler targeting **NVIDIA A100 (SM80)**. Instead of acting as an unrestricted general-purpose Python or CUDA compiler, it compiles **explicitly supported contracts** directly to OpenAssembler-generated SM80 SASS packaged inside loadable ELF cubins:

- **Zero vendor GPU fallback:** Unsupported PyTorch ops, dynamic control flow, or unmodeled PTX forms fail loudly with source locations (`<file>:<line>`). Nothing falls back to Triton, TorchInductor, cuBLAS, or `ptxas`-emitted kernel text.
- **Fixed-shape specialization:** Every compiled model plan specializes to exact input shapes (including batch size and sequence length) so OpenAssembler can emit deterministic buffer layouts, storage views, and tuned kernels.
- **Minimal NVIDIA tool usage:** `nvcc` parses CUDA C/C++ into PTX, `ptxas` builds the donor ELF container whose `.text` sections are overwritten by OpenAssembler (`native_ownership.py` checks executable-section provenance), and `nvdisasm` emits human-readable SASS listings.

```mermaid
flowchart LR
  subgraph K["Standalone Kernel Route"]
    PY["Python @kernel"] --> PTX["PTX Module"]
    CU["CUDA C/C++ (.cu/.cpp)"] -->|"nvcc --ptx"| PTX
    PTXIN[".ptx Source"] --> PTX
  end

  subgraph M["PyTorch Model Route"]
    REPO["Model + train.py"] -->|"Static AST Discovery"| CFG["Contract / openassembler.toml"]
    CFG -->|"Meta FX Capture (CPU)"| AD["Graph Autodiff + Loss + Optim"]
    AD -->|"Model Kernel Recipes"| PTX
  end

  PTX --> BACK["SM80 Backend (RA · Spill · Sched · Tensor)"]
  BACK --> ENC["128-bit Encoder + ELF Container Splice"]
  ENC --> CUBIN["OA-owned .cubin + .sass + manifest"]
  CUBIN --> RUN["CUDA Driver Runtime (Local · SSH · Modal)"]
```

## Two routes, one backend

1. **Standalone kernel route ([KERNELS.md](KERNELS.md)):** Accepts typed Python (`@kernel` functions parsed statically without importing), CUDA C/C++ (`__global__`, with automatic host-block isolation for PyTorch extension `.cu` files), and `.ptx`. Also includes checked shape-contract generators (`gemm` and `rowwise`) and `fastmm` research plans.
2. **PyTorch model route ([MODELS.md](MODELS.md)):** Statically scans an unmodified repository (`inspect --preflight`) to infer model factories, configs (`@dataclass`/`SimpleNamespace`), shapes/dtypes, training mode, loss, optimizer, LR schedule, and ergonomics flags (`dropout`, `allow_inplace`), without executing training scripts. A CPU worker captures the forward graph via `OAFxTracer`, builds backward/loss/optimizer steps, and lowers every step to OA kernels (including registered `custom_op` / `[[model.custom_ops]]` kernels).

For practical day-to-day workflows on an ML repository, follow [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md) or hand [ML_REPO_AGENT_PROMPT.md](ML_REPO_AGENT_PROMPT.md) to a coding agent.

## Verification & evidence boundaries

Every check in OpenAssembler establishes a specific claim and intentionally avoids overclaiming beyond its boundary:

| Check | What it verifies | What it does **not** establish |
|---|---|---|
| `inspect REPO --preflight` | Static model/kernel discovery, common traps (`ADAM_ZERO_GRAD_BIAS_TRAP`), blockers, and optional local CPU FX trace | Hardware numerics or runtime speed |
| Standalone `compile --verify` | OA-encoded SASS vs PTX reference interpreter on generated inputs (plus `0xdeadbeef` register poisoning and `0xa5` buffer canaries) | Intended math semantics or hardware-only timing/convergence hazards |
| Model `compile --verify` | Model outputs, loss, gradients, updated weights, optimizer state, and each custom op against CPU PyTorch for configured shapes/steps | Unseen shapes/batch sizes, real dataset generalization, or infinite-horizon stability |
| `run --spec` + `reference` | Actual A100 GPU outputs against an independent reference (e.g., NumPy) within spec tolerance | Correctness outside the spec's shapes/inputs |
| Performance benchmarks | Paired timing on a named A100 SKU under stated boundary (kernel-only vs whole-step) and source/dispatch identity | Universal speedups across unmeasured shapes or other GPUs |

See [STATUS.md](STATUS.md) for current coverage and [RESEARCH.md](RESEARCH.md) for full experimental results, negative controls, and open caveats.

## Canonical page ownership

Each topic has a single authoritative document in `docs/`:

| Document | Authoritative scope |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | Installation, backends (`modal`, SSH, `local`, macOS Colima), first builds, setup troubleshooting |
| [COMMANDS.md](COMMANDS.md) | Every CLI subcommand, flag, launch spec (`--spec`), and exit code (checked by `tools/check_docs.py`) |
| [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md) | End-to-end engineer playbook for compiling/adapting ML repositories and writing `@kernel` / `custom_op` extensions |
| [DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md) | Live compilation stage checklist UI (`--progress`), compiler-grounded assisted discovery (`local`, `nemotron`, `ollama`, `hybrid`), memory guard, and Gap G55 / `01`–`10` empirical evaluations |
| [ML_REPO_AGENT_PROMPT.md](ML_REPO_AGENT_PROMPT.md) | Ready-to-paste prompts for AI coding agents adapting an ML repository |
| [MODELS.md](MODELS.md) | Canonical `[model]` TOML schema, PyTorch operator support matrix, numerics, CUDA graphs, and Python API |
| [KERNELS.md](KERNELS.md) | Typed Python `@kernel`/`@device`, PTX, CUDA C/C++, `gemm`, `rowwise`, and parallel directory builds |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Pass-by-pass compiler, encoder, ELF container, emulator, and model runtime internals |
| [SM80_NOTES.md](SM80_NOTES.md) | Black-box A100 microarchitecture, 128-bit encoding, latency tables, `HMMA` numerics, and `ncu` findings |
| [STATUS.md](STATUS.md) | Headline results (`openassembler status`), Dec 7 parity data, `G01`–`G51` gap register, and priorities |
| [RESEARCH.md](RESEARCH.md) | Synthesis of experimental campaigns and the complete 82-idea research ledger |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Contributor setup, test suites, compiler/claim rules, and Homebrew release automation |
