# Architecture

OpenAssembler has two front halves (standalone kernels and PyTorch models) that
share one SM80 machine backend and runtime. NVIDIA tools are used only where
noted: nvcc parses CUDA C/C++ into PTX, ptxas provides the ELF container that OA
fills with its own code (and a same-source comparison binary), and nvdisasm
prints the final SASS.

```mermaid
flowchart TB
    REPO[Repository] --> MODEL[PyTorch model: config or discovery]
    REPO --> STATIC[PTX / CUDA C/C++ / typed Python kernels]
    MODEL --> CAP[CPU FX capture at exact shapes]
    CAP --> GRAPH[Supported graph + symbolic backward]
    GRAPH --> PLAN[Storage views and liveness plan]
    PLAN --> OPS[OA kernel generators: GEMM, conv, reductions, pointwise, loss, optimizer]
    OPS --> PTX[PTX]
    STATIC --> FRONT[Python frontend / nvcc / raw PTX]
    FRONT --> PTX
    PTX --> SEL[OA instruction selection and register allocation]
    SEL --> SCHED[Scheduling with scoreboards and tensor dependencies]
    SCHED --> ENC[OA SM80 encoder]
    ENC --> SPLICE[Replace executable text and metadata in a ptxas-built container]
    SPLICE --> BUNDLE[Saved cubins, launch plan, ownership ledger]
    BUNDLE --> RUN[Runtime: local, SSH or Modal]
    RUN --> GPU[A100]
```

## Standalone kernel pipeline

<p align="center"><img src="../figs/OA_arch1.png" alt="OpenAssembler standalone pipeline" width="700"></p>

1. **Frontend.** `pyfront/` parses `@kernel` functions (without importing the file)
   and emits PTX; `cppfront.py` runs `nvcc --ptx`; `ptx/` parses PTX and is also
   the reference interpreter.
2. **Selection and allocation** (`backend/ra.py`). Lowers PTX to SM80 instructions
   over virtual registers, removes dead code and copies, allocates aligned register
   groups, and spills to local memory when registers run out. Arithmetic with
   exceptional cases (division, reciprocal, square root, conversions) reuses
   recorded ptxas instruction sequences (`backend/ptxas_fragments.json`); constant
   integer division uses a proven multiply-high lowering (`opt/divconst.py`).
3. **Scheduling** (`backend/compile.py`, `sched.py`, `unroll.py`). Assigns stall
   counts and scoreboards from measured A100 latencies, keeps read-after-write and
   write-after-read edges for variable-latency operations, and optionally unrolls
   loops. Tensor code (`backend/tensor.py`) keeps conservative HMMA spacing and
   async-copy/LDSM protections.
4. **Encoding** (`isa/`). Template- and field-map-based 128-bit SM80 encoder built
   from `specs/sm_80`; out-of-range fields fail instead of truncating.
5. **Container** (`container/`). Takes a ptxas-built cubin for the same PTX,
   replaces each kernel's `.text` section, fixes exit offsets and register-count
   metadata. `native_ownership.py` verifies that every executable section is OA's.
6. **Verification** (`emu/`, `verify.py`). Functional SASS emulator compared bit
   for bit with the PTX interpreter.

## Model pipeline

`modelfront/` captures a CPU `nn.Module` with torch FX (`graph.py`), builds the
backward graph itself, plans storage (`optimization.py`), emits one OA kernel per
operation, and saves a bundle. The runtime (`runtime.py`) loads it through the CUDA
driver with ctypes; PyTorch supplies only tensor storage and the stream.

| Module | Role |
|---|---|
| `graph.py` | FX capture, op lowering, autodiff |
| `discovery.py`, `frontend.py`, `worker.py`, `modal_app.py` | Model discovery, repository builds, the capture/replay worker |
| `kernels.py` | Kernel dispatch and plan validation |
| `kernels_general.py` | Register-tiled FP32 GEMM, implicit-GEMM convolution, deterministic reductions, wide-row softmax/LayerNorm |
| `kernels_nn.py`, `kernels_semantics.py`, `kernels_coverage.py` | Softmax, LayerNorm, BatchNorm, attention, embeddings, cross-entropy, algebra and indexing |
| `kernels_pointwise.py`, `kernels_pool.py`, `kernels_ragged.py`, `kernels_conv.py`, `kernels_concat.py`, `kernels_batched.py` | Activations, pooling, `EmbeddingBag`, convolution shapes, concat, permutes |
| `kernels_tensor*.py`, `kernels_training.py`, `tensor_*.py` | FP16 tensor-core recipes for the `f16_rne_f32_accum` mode |
| `optimizer.py`, `kernels_optimizer.py` | SGD/Adam/AdamW policies and update kernels |
| `runtime.py`, `replay.py` | Launches, per-phase CUDA graphs, forward fast path, device status checks, whole-step graph replay |
| `autograd.py`, `checkpoint.py`, `decode.py`, `model_cache.py` | Python API, checkpoints, KV decoding, bundle cache |
| `reference.py` | CPU reference used by `--verify` |

## Repository and transport

| Location | Role |
|---|---|
| `cli.py`, `ui/` | Command parser and interactive shell |
| `repository.py`, `project.py`, `build.py`, `workflow.py` | Discovery, output layout and locks, manifests, compile pipeline |
| `runner.py`, `gpu/` | Buffers, launch specs, CUDA driver bindings, workers |
| `transport.py`, `remote_build.py`, `build_modal.py` | Local, SSH and Modal execution |
| `gemm*.py`, `rowwise*.py`, `kernels/` | `gemm` and `rowwise` generators, exact dispatch tables, A100 tuning |
| `fastmm/` | Low-rank / AlphaTensor matrix-multiply research (`fastmm` command) |
| `torchfront/` | Archive helpers from the retired Inductor route; no execution entry points |

Outside the package: `specs/` and `corpus/` hold encoding data and probe inputs,
`tools/` maintenance scripts, `exp/` and `compiler_exp/` experiment drivers and raw
results (never imported by production code), and `docs/evidence/` retained A100
measurements, some of which the encoder hashes.

## Dependencies

| Task | Needs | GPU |
|---|---|---|
| Install, inspect, dry run | Python 3.12+ (Homebrew bundles it) | No |
| Compile PTX or typed Python | `ptxas`, `nvdisasm` (CUDA 12.8) locally, or Modal/SSH | No |
| Compile CUDA C/C++ | Also `nvcc` and a compatible host compiler | No |
| Capture a model | CPU PyTorch 2.7.1 in the worker (Modal provides it) | No |
| Run kernels or models | Linux, NVIDIA driver, A100 | Yes |

On macOS the CUDA tools run in a Colima Linux VM (`openassembler-fetch-cuda`,
`openassembler-cuda`); macOS cannot run cubins. On Linux, tools come from `PATH`
or `OPENASSEMBLER_CUDA_HOME`.

The low-level hardware findings behind the backend are in
[SM80_NOTES.md](SM80_NOTES.md).
