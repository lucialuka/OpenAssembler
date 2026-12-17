<p align="center">
  <img src="figs/openassembler_logo.png" width="820" alt="OpenAssembler">
</p>

<h1 align="center">OpenAssembler</h1>

**Compile customized GPU kernels and Python model graphs to native NVIDIA SASS and cubins.**

OpenAssembler targets **A100 / SM80**. Its native backend selects instructions,
allocates registers, schedules dependencies and encodes GPU machine code.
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
    If you do not have access to real NVIDIA hardware, you can use Modal for A100 and other Nvidia hardware. Just enter:

```bash
modal setup
```
</details>

---

Start OpenAssembler from your terminal:

```bash
openassembler
```

The logo appears each time you open the interactive shell. At its prompt, enter
commands directly. In your own ML repository, omit the path to use the current
directory: `inspect`, `compile --backend modal --verify`, then
`run --backend modal`. Your ML environment can stay active; OpenAssembler uses
its installed compiler runtime. See [getting started](docs/GETTING_STARTED.md).

From a source checkout, try the vector-add example on Modal:

```bash
compile examples/vector_add.py --backend modal --out-dir output/first-kernel --verify
run output/first-kernel --spec examples/run_spec.json --backend modal
exit
```
Choose one backend: `modal`, `local`, or an SSH destination such as `user@host`.
Local Linux supports compilation and execution with the required CUDA toolkit,
driver and A100. macOS supports local compilation through Colima; use Modal or
SSH for GPU execution. Type `help`, `help compile`, or press Tab for completion.
Type `exit` or press Ctrl-D to return to your terminal.

If an old Python environment shadows the Homebrew executable, run `deactivate`
in your terminal, then launch `openassembler` again. The
[getting-started guide](docs/GETTING_STARTED.md) covers local Linux, macOS/Colima
and SSH setup, the first kernel and model, and troubleshooting.

> [!NOTE]
> For more detailed installation guide and some of the experimental runs, plz visit [Getting Started](docs/GETTING_STARTED.md)

## Supported inputs

| Input | Compilation route |
|---|---|
| PTX | OpenAssembler parses admitted PTX and compiles it with the native backend. Best for customized MMA (Matrix Multiplication and Addition) operation |
| Typed Python kernels | **Customized Python kernels use `@kernel` at the top level.** The supported `@kernel` subset lowers to PTX, then uses the native backend. |
| CUDA C/C++ device sources | nvcc emits PTX; OpenAssembler compiles the admitted PTX. PyTorch C++ extension `.cu` host blocks (`torch/extension.h`, `PYBIND11_MODULE`, `<<<...>>>`) are isolated automatically. |
| Python model repositories | Zero-config static discovery (including training contracts from `train.py`) or an optional `openassembler.toml` captures supported CPU PyTorch graphs and generates native kernels. |
| Generated GEMM and rowwise kernels | Dedicated generators compile bounded shape and policy contracts. |

These are bounded compiler contracts. Arbitrary Python programs, unsupported
operations, host launch rewriting and architectures beyond SM80 are not
supported. Unsupported GPU operations fail explicitly. The production route
does not use Triton, Inductor or vendor GPU fallback. See
[MODELS.md](docs/MODELS.md) for supported PyTorch operations and
[KERNELS.md](docs/KERNELS.md) for the kernel-language subsets.

## Build, inspect and run

>[!NOTE]
>Most idiomatic PyTorch repositories (including training scripts, `nn.MultiheadAttention`, GQA, `Dropout`, `inplace=True`, `F.pad`, dataclass configs, 3-D cross-entropy with `ignore_index`/`label_smoothing`, and PyTorch extension `.cu` files) now build directly without writing `openassembler.toml` or editing source code: run `inspect /path/to/repo --preflight`, then `compile /path/to/repo --backend modal --verify` and `run /path/to/repo --backend modal --verify-application`.
>
>For overrides (`openassembler init`, `openassembler.toml`), custom `@kernel` Python functions, and remaining limitations, see the [***Guide for Engineers***](docs/ML_REPO_GUIDE.md).
>
>To have a coding agent run preflight and make only minimal adjustments where needed, use the [***Prompt for Your Agent***](docs/ML_REPO_AGENT_PROMPT.md).

After starting `openassembler`, use the same repository path across the workflow:

    inspect /path/to/repo --preflight
    compile /path/to/repo --backend modal --verify
    run /path/to/repo --backend modal --verify-application

Use cnr to compile and run in one command. The compile step writes a manifest,
cubins, and readable SASS listings by default. Model bundles also save their
graph plan, weights and launch metadata. Run loads saved artifacts and does not recompile.
See the [command reference](docs/COMMANDS.md) for flags, defaults, outputs and
launch specifications.

For Python models, [MODELS.md](docs/MODELS.md) covers discovery, configuration,
supported operations, training and the Python API.

## Architecture and results

PTX, typed Python and CUDA source converge on PTX before OpenAssembler's SM80
backend. PyTorch models are captured on the CPU with torch FX, differentiated,
and lowered to OA-generated kernels. NVIDIA tools parse CUDA C/C++ and supply the
cubin container; every executed instruction is OpenAssembler's. See
[ARCHITECTURE.md](docs/ARCHITECTURE.md).

On an A100, OpenAssembler was faster than Inductor/Triton in 23 of 24 small
and standard model measurements from the December 7 sweep. The broader
benchmark branch reached parity on 2 of 10 attempted large inference cases.
Same-source ptxas remains faster on measured tensor GEMMs. [Performance results
and open gaps](docs/STATUS.md)

## Documentation

Start at the [documentation home](docs/README.md).

For a guided overview of the architecture, compilation paths, workflows, and
evidence, see the [OpenAssembler Wiki](docs/WIKI.md).

| Reference | Use it for |
|---|---|
| [Getting started](docs/GETTING_STARTED.md) | Install, backends, first kernel and model, troubleshooting |
| [Models](docs/MODELS.md) | PyTorch model compilation, training and runtime |
| [Discovery & stages](docs/DISCOVERY_HARNESS.md) | Live CLI stage checklist and compiler-grounded assisted model discovery |
| [Kernels](docs/KERNELS.md) | PTX, CUDA C/C++ and typed Python kernel support |
| [Commands](docs/COMMANDS.md) | CLI syntax, options and outputs |
| [Status](docs/STATUS.md) | Current results and known gaps |
| [Development](docs/DEVELOPMENT.md) | Contributor setup, tests and rules |

The compiler and runtime live in openassembler/. Examples are in examples/,
regressions in tests/, and experiments with their raw results in exp/ and
compiler_exp/.

Licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

## Star History 

<a href="https://www.star-history.com/?repos=lucialuka%2Fopenassembler&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=lucialuka/openassembler&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=lucialuka/openassembler&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=lucialuka/openassembler&type=date&legend=top-left" />
 </picture>
</a>
