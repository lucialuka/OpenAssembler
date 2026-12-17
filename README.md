<p align="center">
  <img src="figs/openassembler_logo.png" width="820" alt="OpenAssembler">
</p>

<h1 align="center">OpenAssembler</h1>

**Compile customized GPU kernels and Python model graphs directly to native NVIDIA SASS and cubins.**

OpenAssembler targets **NVIDIA A100 (`SM80`)**. Its native backend selects instructions,
allocates registers, schedules dependencies, and encodes GPU machine code.
Production execution loads OpenAssembler-owned cubins through the CUDA driver.

<h4 align="center"> Python 3.12+ · Linux and macOS · Apache 2.0 </h4>
<p align="center">
 <a href="https://www.star-history.com/lucialuka/openassembler">
  <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=lucialuka/OpenAssembler&type=rank&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=lucialuka/OpenAssembler&type=rank" />
   <img alt="Star History Rank" src="https://api.star-history.com/badge?repo=lucialuka/OpenAssembler&type=rank" />
  </picture>
 </a>
</p>

## CLI Demo
<p align="center">
  <video controls src="figs/demo.mp4" width="800" title="OpenAssembler CLI Demo"></video>
</p>

## Quick start

Install with Homebrew and authenticate Modal once:
```bash
brew tap lucialuka/openassembler https://github.com/lucialuka/OpenAssembler
brew install lucialuka/openassembler/openassembler
```
<details>
  <summary>If you are using Modal</summary>
    If you do not have access to local NVIDIA hardware, you can run A100 jobs on Modal:

```bash
modal setup
```
</details>

---

Start OpenAssembler from your terminal:

```bash
openassembler
```

At the interactive prompt, enter commands directly (`inspect`, `compile --backend modal --verify`,
then `run --backend modal`). Your project's Python environment can stay active; OpenAssembler uses
its installed compiler runtime. See [Getting Started](docs/guides/GETTING_STARTED.md).

From a source checkout, try the vector-add example on Modal:

```bash
compile examples/vector_add.py --backend modal --out-dir output/first-kernel --verify
run output/first-kernel --spec examples/run_spec.json --backend modal
exit
```
Choose one backend: `modal`, `local`, or an SSH destination such as `user@host`.
Local Linux supports compilation and execution with CUDA tools and an A100;
macOS supports local compilation through Colima with GPU execution via Modal or SSH.
If an older Python environment shadows Homebrew, run `deactivate` and relaunch `openassembler`.

> [!NOTE]
> For detailed installation steps across Modal, SSH, Linux, and macOS/Colima, plus troubleshooting, see [Getting Started](docs/guides/GETTING_STARTED.md).

## Supported inputs

| Input | Compilation route |
|---|---|
| PTX | Parses admitted SM80 PTX and compiles through the native backend. |
| Typed Python kernels | Top-level `@kernel` functions are AST-compiled (never imported) to PTX, then SM80 SASS. |
| CUDA C/C++ device sources | `nvcc` emits PTX; OA compiles it. PyTorch C++ extension `.cu` host blocks (`torch/extension.h`, `PYBIND11_MODULE`, `<<<...>>>`) are isolated automatically. |
| Python model repositories | Zero-config static discovery (plus optional `--discovery-assistant`) or `openassembler.toml` captures CPU PyTorch graphs and emits native kernels. |
| Generated GEMM & rowwise kernels | Checked generators (`gemm`, `rowwise`) compile explicit shape and dispatch contracts. |

These are bounded compiler contracts: arbitrary Python, dynamic control flow, and architectures
beyond SM80 are rejected with exact source lines and zero vendor GPU fallback. See
[MODELS.md](docs/reference/MODELS.md) and [KERNELS.md](docs/reference/KERNELS.md).

## Build, inspect and run

> [!NOTE]
> Most idiomatic PyTorch repositories (including `nn.MultiheadAttention`, GQA, `F.pad`, training `Dropout`, `inplace=True`, `dataclass`/YAML configs, static FP32 `torch.einsum`, `ConvTranspose1d/2d`, `BatchNorm` running state, `argmax`/`argmin`, `torch.gather`/`index_select`, 3-D cross-entropy, and PyTorch extension `.cu` files) build without modifying source code or writing `openassembler.toml`.
>
> See the [ML Repo Guide](docs/guides/ML_REPO_GUIDE.md) for the engineer workflow, or hand [ML Repo Agent Prompt](docs/guides/ML_REPO_AGENT_PROMPT.md) to a coding agent.

```text
inspect /path/to/repo --preflight
compile /path/to/repo --backend modal --verify
run /path/to/repo --backend modal --verify-application
```

Use `cnr` to compile and replay in one command (pass `--discovery-assistant local|ollama|nemotron|hybrid`
for complex multi-file repos or `--example-batch FILE.npz` for saved input/target batches). See
[COMMANDS.md](docs/reference/COMMANDS.md) for all flags and `--spec` launch options.

## Architecture and results

PTX, typed Python, CUDA C/C++, and PyTorch FX graphs converge on OpenAssembler's SM80 backend,
128-bit ISA encoder, and ELF cubin container (`ARCHITECTURE.md`). Measured highlights on A100:
- **`3.43×` / `2.31×`** MobileNet inference speedup (`1.27×` standard training) vs. Inductor;
- **`31.23 µs`** fused short-query FP32 decode attention (`8,192` keys; `54.27 µs` with cache append vs. `126.08 µs` Inductor);
- **`8.96 µs`** fused small batched `einsum` projections (`8.20×` faster than Inductor);
- **`30.59 µs`** fwd / **`326.40 µs`** MSE+SGD on selected FP32 `Linear + gather` (`10.66×` / `2.64×` vs. Inductor);
- **`5,862`** local tests & **`24/24`** Modal zero-TOML A100 repo checks passing (`ptxas`/Inductor gaps remain on large dense shapes).

See [STATUS.md](docs/STATUS.md), [BENCHMARKS.md](docs/research/BENCHMARKS.md), and
[RELEASE_NOTES.md](docs/RELEASE_NOTES.md).

## Documentation

Start at the **[Documentation Hub](docs/README.md)**.

| Category | Document | Focus |
|---|---|---|
| Overview | [Status](docs/STATUS.md) · [Release Notes](docs/RELEASE_NOTES.md) | Headline results (`openassembler status`), test gates, `G01`–`G59` gaps, `v1.0.0` notes |
| Guides | [Getting Started](docs/guides/GETTING_STARTED.md) · [ML Repo Guide](docs/guides/ML_REPO_GUIDE.md) | Install, backends, end-to-end ML workflow, `@kernel`/`custom_op`, troubleshooting |
| Discovery & Agent | [Discovery Harness](docs/guides/DISCOVERY_HARNESS.md) · [Agent Prompt](docs/guides/ML_REPO_AGENT_PROMPT.md) | `--progress` stage UI, `--discovery-assistant` modes, copy-paste coding agent prompts |
| Reference | [Models](docs/reference/MODELS.md) · [Kernels](docs/reference/KERNELS.md) · [Commands](docs/reference/COMMANDS.md) | PyTorch ops & `[model]` schema, kernel subsets, every CLI command & `--spec` flag |
| Internals | [Architecture](docs/architecture/ARCHITECTURE.md) · [SM80 Notes](docs/architecture/SM80_NOTES.md) · [Development](docs/architecture/DEVELOPMENT.md) | Compiler passes, A100 ISA/latencies/hazards, contributor rules & releases |
| Research | [Benchmarks](docs/research/BENCHMARKS.md) · [Research Ledger](docs/research/RESEARCH.md) · [Explorer](docs/research/openassembler_explorer.html) | Full A100 tables, experimental synthesis, 82-idea ledger, interactive browser view |

The compiler and runtime live in `openassembler/`, examples in `examples/` and `testcases/`,
tests in `tests/`, and isolated experiment drivers in `exp/` and `compiler_exp/`.

Licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

## Star History 

<a href="https://www.star-history.com/?repos=lucialuka%2Fopenassembler&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=lucialuka/openassembler&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=lucialuka/openassembler&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=lucialuka/openassembler&type=date&legend=top-left" />
 </picture>
</a>
