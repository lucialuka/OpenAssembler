# OpenAssembler documentation

OpenAssembler compiles PyTorch model graphs and bounded GPU kernels (typed Python `@kernel`, CUDA C/C++, and PTX) into native **NVIDIA A100 (SM80) SASS and cubins**, with no Triton, Inductor, `ptxas`, or cuBLAS fallback in the production route.

## Choose your path

### ML scientists & model engineers

| Goal | Read |
|---|---|
| Install OpenAssembler and run your first model or kernel | [GETTING_STARTED.md](GETTING_STARTED.md) |
| Compile and verify an existing PyTorch repository (zero-config workflow, preflight, overrides) | [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md) |
| Have an AI coding agent inspect and adapt your ML repository | [ML_REPO_AGENT_PROMPT.md](ML_REPO_AGENT_PROMPT.md) |
| Check the full supported PyTorch ops, `[model]` TOML schema, `custom_op`, and Python API | [MODELS.md](MODELS.md) |
| Inspect live CLI compilation stages (`--progress`) and the compiler-grounded discovery harness (`local`, `nemotron`, `ollama`, `hybrid`) | [DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md) |
| Browse verified example repositories | [testcases/](../testcases/) · [repo_adaptation corpus](../compiler_exp/repo_adaptation/corpus/) |

### Kernel authors & CLI users

| Goal | Read |
|---|---|
| Write typed Python `@kernel`/`@device` kernels, CUDA C/C++ (incl. PyTorch `.cu` extensions), or PTX | [KERNELS.md](KERNELS.md) |
| Look up any CLI subcommand, flag, launch spec (`--spec`), or exit code | [COMMANDS.md](COMMANDS.md) |

### Systems, compiler & GPU microarchitecture readers

| Goal | Read |
|---|---|
| High-level mental model, verification levels, and documentation boundaries | [WIKI.md](WIKI.md) |
| Detailed compiler architecture: frontends, IR, RA, spilling, scheduling, SM80 ISA, ELF splicing, emulator, and model runtime | [ARCHITECTURE.md](ARCHITECTURE.md) |
| A100 (SM80) 128-bit encoding, latencies, `HMMA` numerics, `ncu` profiles, and hardware hazards | [SM80_NOTES.md](SM80_NOTES.md) |
| Current measured results, gap register, and priorities | [STATUS.md](STATUS.md) |
| Experimental synthesis (Dec 7 CUDA 13.0 parity, GEMM audit, 3-task audit) and 82-idea outcome ledger | [RESEARCH.md](RESEARCH.md) |

### Contributors

| Goal | Read |
|---|---|
| Local setup, test suites, compiler/claim rules, doc ownership, and Homebrew release automation | [DEVELOPMENT.md](DEVELOPMENT.md) |

## Evidence & experiment directories

- [docs/evidence/](evidence/) holds retained hardware measurement records, including SHA-256-indexed SM80 encoding artifacts (`a100-mma/encoding/`), corrected 42-pair RAW latency sweeps (`a100-latency/`), and baseline operator studies.
- `exp/` and `compiler_exp/` at the repository root hold isolated experiment drivers and raw logs (never imported by production code).
