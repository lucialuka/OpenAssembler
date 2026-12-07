# OpenAssembler Wiki

A technical map of OpenAssembler: what it compiles, how its main paths fit
together, how to use the results, and where to look for implementation details.
This page is an overview; the linked reference pages own the full supported
contracts and command options.

## Contents

- [What OpenAssembler does](#what-openassembler-does)
- [Two compilation paths](#two-compilation-paths)
- [Compiler architecture](#compiler-architecture)
- [Working with an ML repository](#working-with-an-ml-repository)
- [Typical workflows](#typical-workflows)
- [Verification and evidence](#verification-and-evidence)
- [Performance and dispatch](#performance-and-dispatch)
- [Repository map](#repository-map)
- [Important limits](#important-limits)
- [Canonical reference pages](#canonical-reference-pages)

## What OpenAssembler does

OpenAssembler compiles bounded GPU programs for NVIDIA A100 GPUs (SM80). Its
native backend selects instructions, allocates registers, schedules
dependencies, encodes SASS, and packages loadable cubins. The production path
launches OpenAssembler-generated GPU instructions through the CUDA driver.

There are two main ways to use it:

1. Compile a standalone kernel written as typed Python with `@kernel`, CUDA
   C/C++, or PTX.
2. Compile a supported PyTorch model graph, optionally alongside standalone
   kernels in the same repository.

OpenAssembler is a contract-based compiler. Static discovery and tracing tell
it which model, input shapes, dtypes, loss, and training options to build. If an
operation falls outside the supported contract, the build reports the blocker
instead of silently delegating GPU work to Triton, Inductor, cuBLAS, or ptxas.

## Two compilation paths

### Standalone kernels

| Source | Frontend | Native compilation |
|---|---|---|
| PTX | OpenAssembler PTX parser | Scalar or restricted tensor backend |
| Typed Python | OpenAssembler parses top-level `@kernel` functions without importing the file | Python frontend emits PTX, then the native backend compiles it |
| CUDA C/C++ | `nvcc` parses and emits PTX | OpenAssembler compiles the admitted PTX |

CUDA C/C++ host code and launch sites are not compiled into the application.
PyTorch extension `.cu` files can be handled by isolating the device code, but
the model or launch integration still needs to use an OpenAssembler custom op
or a standalone launch specification.

### PyTorch models and training

The model route has two distinct steps:

1. **Discover a contract.** OpenAssembler scans Python source statically,
   without executing the training script. It can infer a model factory,
   dataset batch shapes and dtypes, training mode, common losses and
   optimizers, learning-rate schedules, and selected training flags from
   supported source patterns. `inspect --preflight` shows what it found and
   where an override may be needed.
2. **Capture and compile the model.** The selected model factory is created on
   the CPU. A meta-backed PyTorch FX tracer captures the model's forward graph
   at fixed input shapes. OpenAssembler differentiates the captured graph,
   adds the selected loss and optimizer behavior, and builds native kernels and
   a saved runtime plan.

The data loader and host training loop are not turned into GPU code. They are
read only as inputs to static discovery; OpenAssembler builds its own GPU step
from the inferred or configured contract. The original repository is not
rewritten. Discovery saves an `output/inferred-openassembler.toml` that can be
reviewed or edited.

An explicit or partial `openassembler.toml` can select a factory, override
shapes or training options, set worker requirements, or register custom
kernels. CLI flags can override many of the same values for one build.

## Compiler architecture

### Standalone kernel path

```text
typed Python ─┐
CUDA C/C++ ────┼─> PTX ─> PTX parse/reference model ─> select and allocate
PTX ──────────┘                                         │
                                                       v
  cubin container <─ ELF metadata and ownership <─ encode and schedule SASS
```

The main stages are:

1. **Frontend:** Python emits PTX; CUDA C/C++ uses `nvcc --ptx`; PTX enters
   directly.
2. **Selection and allocation:** PTX operations lower to SM80 instructions
   over virtual registers. Dead code and copies are removed; aligned register
   groups are allocated; register or predicate pressure can spill to local
   memory within bounded limits.
3. **Scheduling:** The scheduler applies measured A100 dependency rules,
   scoreboard behavior, and control-flow convergence requirements. Tensor
   instructions use a separate, conservative pipeline with async-copy and
   fragment-load protections.
4. **Encoding:** The SM80 encoder packs supported instruction templates and
   field maps into 128-bit instruction words and rejects fields outside their
   admitted ranges.
5. **Packaging and audit:** A ptxas-built ELF container supplies metadata. The
   build replaces kernel text with OpenAssembler-generated words, updates
   resource metadata, and audits executable sections for ownership.
6. **Verification:** The SASS emulator is compared with the PTX reference
   interpreter. Hardware-specific behavior still requires hardware checks.

`ptxas` is used for CUDA parsing where appropriate and as a cubin container
source; the normal production route does not execute ptxas-generated kernel
text. The build records ownership so modified or substituted cubins are
rejected at runtime.

### Model path

The model frontend writes a plan containing tensors, operation steps, gradients,
and runtime metadata. OpenAssembler emits kernels for those steps, plans
storage, and saves weights and native binaries. The runtime binds buffers and
launches the saved plan through the CUDA driver. PyTorch is used for CPU model
capture, tensor storage integration, and the CPU reference checks; it is not a
GPU fallback for the production model route.

## Working with an ML repository

Start by inspecting the repository:

```text
inspect /path/to/repo --preflight
```

Preflight reports discovered model and kernel candidates, inferred training
settings, extension-kernel handling, foreign Triton or Numba kernels, common
traps, and graph blockers. It can also run a CPU FX trace when local PyTorch is
available.

The model path supports fixed shapes per compiled plan. A different batch size
or sequence length generally needs a separate build. Discovery is a convenience
layer, not a promise that every training script can be translated: unsupported
operations and ambiguous contracts need an override, a registered custom op,
or a source change.

Custom kernels can be called from model code through `openassembler.ops.custom_op`
or registered in TOML. The custom kernel may be typed Python, CUDA C/C++, or
PTX. Training requires a supported derived gradient or a supplied backward
kernel; each custom op can be checked against its CPU reference.

The complete operation list, configuration fields, custom-op contract, and
shape/numerics rules are in [MODELS.md](MODELS.md) and
[ML_REPO_GUIDE.md](ML_REPO_GUIDE.md).

## Typical workflows

### Compile and run a model repository

From the interactive `openassembler` shell, or by prefixing commands with
`openassembler` in a regular terminal:

```text
inspect /path/to/repo --preflight
compile /path/to/repo --backend modal --verify
run /path/to/repo --backend modal --verify-application
```

`compile` can build the model and discovered repository kernels together.
`--verify` checks the compiled model against a CPU reference for the configured
shapes and verification steps. `run` loads saved artifacts; it does not
recompile source files. `cnr` combines compile and run.

### Compile and run a standalone kernel

```text
compile examples/vector_add.py --backend modal --out-dir output/first-kernel --verify
run output/first-kernel --spec examples/run_spec.json --backend modal
```

Simple 1-D kernels may use the built-in launch harness. Other kernels need a
launch spec defining buffers, argument order, grid, block, optional shared
memory, and outputs to compare.

### Choose an execution backend

- `local`: use a local Linux machine with the required CUDA tools and A100.
- `modal`: use a remote Modal worker; often the simplest route from macOS.
- An SSH destination: build or run on a configured remote Linux A100 host.

macOS can run local CUDA tooling through the repository's Colima setup, but it
cannot execute cubins on the Mac itself. See
[GETTING_STARTED.md](GETTING_STARTED.md) for setup details.

## Verification and evidence

Verification has several levels, and each answers a different question:

| Check | What it checks | What it does not establish |
|---|---|---|
| Standalone `compile --verify` | OA SASS against the PTX interpreter on generated inputs | That the source expresses the intended math, or that all hardware timing and synchronization behavior is correct |
| Model `compile --verify` | Model outputs, loss, gradients, weights, optimizer state, and custom ops against a CPU reference for the configured contract | Correctness for unseen shapes, real training data, or arbitrarily long runs |
| `run --spec` with a reference | Actual GPU output against the independent reference named by the launch spec | Correctness outside the inputs and shapes in that spec |
| Performance result | Timing for the named device, source identity, shapes, and protocol | A universal speedup for other workloads or devices |

The compiler, encoding, and runtime evidence is kept separately from
performance evidence. Read [STATUS.md](STATUS.md) for current results and gaps;
read [RESEARCH.md](RESEARCH.md) and the linked experiment dossiers for the
protocol, raw samples, controls, and limits behind a claim.

## Performance and dispatch

OpenAssembler includes dedicated generators and measured policies for some
workloads:

- `gemm` generates FP16/BF16 tensor-core GEMMs with FP32 accumulation and
  shape/policy dispatch for a bounded measured contract set.
- `rowwise` generates FP32 softmax and population LayerNorm kernels with
  measured CTA geometries for selected widths.
- The model frontend has operation-specific kernels for matrix products,
  convolutions, reductions, normalization, attention, embeddings, and other
  supported graph operations.

Measured dispatch tables are conditional on their exact contracts. Other
shapes use their reference policy. A kernel can be correct without being the
fastest available implementation; see
[STATUS.md](STATUS.md#kernel-level-results) and
[SM80_NOTES.md](SM80_NOTES.md#performance-gap-to-ptxas) for current comparisons.

## Repository map

| Path | Contents |
|---|---|
| `openassembler/pyfront/` | Typed Python `@kernel` frontend |
| `openassembler/ptx/` | PTX parser, interpreter, semantics, and linking helpers |
| `openassembler/backend/` | Instruction selection, register allocation, scheduling, spilling, and tensor lowering |
| `openassembler/isa/` and `specs/sm_80/` | SM80 instruction encoding and recorded forms |
| `openassembler/container/` | CUDA ELF and `.nv.info` cubin handling |
| `openassembler/modelfront/` | Model discovery, FX graph capture, generated kernels, runtime, and training support |
| `openassembler/gpu/`, `runner.py`, `transport.py` | CUDA driver execution, launch planning, and local/remote transport |
| `tests/` | Compiler, runtime, model, and regression tests |
| `examples/`, `testcases/` | Standalone kernels and complete model repositories |
| `exp/`, `compiler_exp/` | Isolated research drivers and retained results; not imported by production code |
| `docs/evidence/` | Retained measurement and validation evidence referenced by docs or experiments |

## Important limits

- **Architecture:** the validated native target is A100 / SM80. Other GPU
  architectures need their own encoding and hardware validation.
- **Language subsets:** typed Python kernels, PTX, CUDA device code, and model
  graphs each have explicit supported forms. They are not general-purpose
  Python or CUDA compilers.
- **Shapes:** model plans specialize to the configured input shapes; dynamic
  shape behavior is not implied by one successful build.
- **Numerics:** model and kernel math modes are explicit. The FP16 matrix mode
  rounds matrix operands to FP16 but retains FP32 accumulation and state; this
  is not a general AMP implementation.
- **Performance:** measured wins apply only to the workload, device, comparison
  boundary, and protocol documented with them. No universal optimality claim is
  made.

Consult [KERNELS.md](KERNELS.md), [MODELS.md](MODELS.md), and
[STATUS.md](STATUS.md) before relying on a particular operation or claim.

## Canonical reference pages

| Page | Use it for |
|---|---|
| [Getting started](GETTING_STARTED.md) | Installation and first build |
| [Commands](COMMANDS.md) | CLI syntax, options, outputs, and launch specs |
| [Models](MODELS.md) | Model capture, operations, training, runtime, and custom ops |
| [Kernels](KERNELS.md) | Typed Python, CUDA C/C++, PTX, and generated kernels |
| [ML repository guide](ML_REPO_GUIDE.md) | Preflight, discovery, overrides, and repository workflow |
| [Architecture](ARCHITECTURE.md) | Compiler and runtime component boundaries |
| [SM80 notes](SM80_NOTES.md) | A100 encoding, dependency, and tensor-core findings |
| [Status](STATUS.md) | Current support, performance, and known gaps |
| [Research log](RESEARCH.md) | Outcomes and evidence for explored ideas |
| [Development](DEVELOPMENT.md) | Contributor setup, checks, and evidence rules |
