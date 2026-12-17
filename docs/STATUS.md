# OpenAssembler status

Last reviewed 2026-12-17. Target: NVIDIA A100 (SM80) only. Every launched GPU
kernel is OpenAssembler-generated SASS; there is no Triton, Inductor, ptxas or
cuBLAS fallback in the production route.

| Area | Current state | Evidence |
|---|---|---|
| Whole-model speed vs Inductor | Latest MobileNet inference reached 3.43×, 2.31× and 0.89× Inductor speed at small, standard and large scales. Standard MobileNet training reached 1.27× with running-state checks, and large training reached 0.48×. Large CNN Energy training reached 0.61×. | [Results](#whole-model-results) |
| Model coverage | Linear/matmul, grouped and depthwise Conv1d/Conv2d, grouped ConvTranspose1d/ConvTranspose2d, pooling, ~20 activations (incl. `inplace=True`), LayerNorm/RMSNorm/GroupNorm/InstanceNorm/BatchNorm (incl. training), masks/`where`/`masked_fill`/`tril`/`triu`, `F.pad`/`stack`/`repeat`/`repeat_interleave`, sin/cos, `nn.MultiheadAttention`, SDPA with GQA (`enable_gqa`), Philox training `dropout = "rng"`, embeddings and dynamic-length ragged bags, MSE and N-D CE with `ignore_index`/`label_smoothing`, tuple/dict outputs, SGD/Adam/AdamW with LR schedules and pure-OA `clip_grad_norm`, and custom kernels called from the model (incl. multi-output backward). | [Model operators](MODELS.md#supported-operations), [repository guide](ML_REPO_GUIDE.md) |
| Model runtime | Per-phase CUDA graphs, guarded forward fast path, on-device index/label checks, checkpoints (incl. `i64`/`bool` buffers & Philox RNG step), bounded KV decode | docs/MODELS.md |
| Kernel inputs | Typed Python `@kernel` (math library, f16/bf16/int8 storage, shuffles, float atomics), CUDA C/C++ (fast math, warp intrinsics, atomics, dynamic shared memory, half/int8, **automatic PyTorch C++ extension `.cu` host-block isolation**), and PTX subsets; unsupported forms fail with a source location | docs/KERNELS.md |
| Generated GEMM | FP16/BF16 tensor-core GEMM with a 44-contract measured dispatch table (36 tuned, 8 baseline); same-source ptxas is still faster on every measured contract | exp/dispatch_tuning/RESULTS.md, compiler_exp/latency_hiding |
| Tests | 5,845 local tests passed. All 23 A100-only repository cases passed separately on Modal. Memcheck, Racecheck, and Synccheck each passed 32 forwards across 16 decode cases and 64 workloads for index reductions. Three discovery fixtures passed A100 compilation and replay. | [Decode verification](../exp/triton_parity/a100_review/README.md#fused-short-query-attention), [index reduction verification](../exp/triton_parity/a100_review/README.md#fp32-index-reductions), [discovery verification](../exp/model_discovery/README.md#local-nemotron-results) |
| Open gaps | Original 51-item register plus acceptance gaps for kernel safety, repository integration, benchmark reproducibility, assisted discovery and compensated TF32 projection performance | [Known gaps](#known-gaps) |

The tabular residual regressor in `testcases/01_tabular_residual_regressor`
passed `cnr --verify` on A100 after omitting the TOML from a temporary copy.
Discovery found `model.py:create_model`, `[32, 16]` FP32 inputs, MSE, and SGD
with momentum `0.9`, weight decay `1e-4`, and learning rate `0.01`. The build
and replay each passed 156 checks over three training iterations and recorded
zero vendor compute launches. `compile`, `compiler`, and `cnr` now render live
stage checklists (`--progress auto|rich|plain|quiet`, streaming `@@OA_STAGE@@`
events across local, SSH, and Modal builds on `stderr`). On the held-out 21-repo
discovery corpus (`17` solvable, `4` negative/security), offline Method 1
(`--discovery-assistant local`, real local ML/RL policy + real CPU FX preflight)
recovered **15/17 (88.2%)** full contracts with **0/21 (0.0%)** incorrect
proposals, **4/4** Group C rejections, and `3.78 ms` warm cache-hit median
latency (`2,068.0 ms` cold subprocess preflight), while Method 2 (`nemotron`)
and `hybrid` reached **17/17 (100.0%)** full-contract accuracy with **0/21**
incorrect proposals under the deterministic simulated LLM fault-injection profile
(`hybrid` cutting API calls **63.0%**, `27 → 10`; live NVIDIA API runs supported
via `--live-nemotron` when `NVIDIA_API_KEY` is set).
[Tabular regression repository](../testcases/01_tabular_residual_regressor) · [Discovery harness & audit](DISCOVERY_HARNESS.md) · [Compilation progress](ML_REPO_GUIDE.md#compilation-progress) · [Discovery evaluation](../compiler_exp/discovery_harness/README.md)

## Whole-model results

### Wider benchmark branch review

The local `openassembler_benchmark_triton` and `openassembler_performance_benchmark`
branches both resolve to `94003b8`. The performance worktree also contains local
benchmark code and reports in `exp/full_ml_benchmark/` and research prototypes
in `exp/perf_research/`. Its A100 report covers 10 model repositories at three
scales in inference and training. OpenAssembler passed 54 of the 60 candidate
checks. The table counts an attempted case in the denominator even when the
candidate failed capture or correctness. A win is a correctness-passing
comparison with an Inductor/OA median steady-state CUDA-event ratio of at least
1.0. [Benchmark review and source paths](../exp/triton_parity/a100_review/README.md)

| Scale | Inference cases passing | Inference at parity or faster | Training cases passing | Training at parity or faster |
|---|---:|---:|---:|---:|
| Small | 9/10 | 9/10 | 10/10 | 9/10 |
| Standard | 9/10 | 9/10 | 10/10 | 6/10 |
| Large | 9/10 | 2/10 | 7/10 | 3/10 |

The branch identified three MobileNet inference capture failures, two
large-model training CUDA illegal-address failures, and one large ViT training
numerical failure. The compiler now preserves the normalization helper when
lowering eval-mode BatchNorm and skips both FP32 GEMM operand loads after the
last K tile. In a focused Modal A100 rerun, all three MobileNet inference
sizes and large MobileNet and Llama training passed OA correctness. Large ViT
training still failed its numerical gate after the first AdamW update.
The original 60-case totals describe the historical run. The broad operator
report passed 257 of 397 shared-process cases, with errors from both compiler
admission and benchmark infrastructure. Use isolated processes to distinguish
unsupported forms from errors after a CUDA context fault.

The follow-up large inference run passed all ten OpenAssembler correctness
gates on Modal A100. All paired Inductor medians were lower. The new trace
data locates the largest gaps in dense FP32 convolution and matrix products.
[Large inference timings](../exp/triton_parity/a100_review/README.md#large-inference-suite)

### BF16 matrix operands on A100

Explicit BF16 matrix operands reduced the diagnostic large Causal Decoder
inference median from 2.42 ms to 0.76 ms. All 82 same-input matrix checks passed
across the four models, and all four BF16 model outputs failed the end-to-end
tolerance. Standard-tolerance training and replay passed for a separate
odd-shape, 35-batch repository. FP32 remains the default.

Tiled BF16 packing reduced a transposed `4096×1024` input from 59.4 to
17.7 µs. A measured GEMM schedule reduced the bare `512×1024×4096` product
from 120.5 to 57.2 µs. The full linear call fell from 177.0 to 126.7 µs,
with the fastest tested Triton tile at 156.4 µs and cuBLAS at 77.4 µs.
Large Residual Regression training fell from 1.30 to 1.07 ms
with bit-identical first-step GPU results across the two
kernel policies. Independent CPU verification still found 72 prediction
values outside tolerance in that model.
[BF16 benchmarks and numeric limits](../exp/triton_parity/a100_review/README.md#bf16-packing-and-matrix-tiling)

### Compensated TF32 projections on A100

Opt-in `tf32x3_f32_accum` generates native Tensor Core instructions for
eligible large forward projections. The A100 runs passed all seven isolated
projection checks and all four large-model output checks. Large Causal
Decoder fell from 1.725 to 1.663 ms and Llama Mini LM fell from 4.243 to
4.106 ms. Inductor took 1.292 and 2.419 ms respectively. The largest isolated
projection without bias was slower than OpenAssembler FP32 in the paired
run. The zero-TOML training test verifies gradients across two representative
batches. [Benchmarks and numerical limits](../exp/triton_parity/a100_review/README.md#compensated-tf32-projections)

### Selected FP32 projection on A100

Eligible last-axis shortlists fuse `Linear` and `gather` in the compiled
forward graph. For `512×8192×512` with 16 picks per row, the paired A100
inference took 30.59 µs versus 391.55 µs for the unfused OpenAssembler
graph and 326.14 µs for Inductor. That case removes a 16 MiB forward tensor.
At batch one, four picks from a `32768×1024` weight matrix took 33.02 µs
versus 103.55 µs for Inductor. Some smaller decode cases still trail Inductor.
[Selected projection benchmark and guard](../exp/triton_parity/a100_review/README.md#selected-fp32-projection)

### FP32 shortlist training on A100

The compiled input and weight gradients skip zero contributions for eligible
shortlists. With 512 input rows, 8,192 classes, 512 features and 16 picks per
row, the forward and backward took 279.30 µs, down from 1,716.22 µs, with
Inductor at 807.04 µs in the same run. The compiler retained the original
OpenAssembler results bit for bit across 11 measured shapes.

With MSE and the SGD update included, OpenAssembler beat Inductor on six of
seven shapes. The 512-row case took 326.40 µs versus 860.42 µs. In the 32-row
case, OpenAssembler took 75.52 µs versus 61.95 µs. The small-batch weight
gradient keeps its dense schedule, and both selected derivatives are still
limited to the measured shape range.
[Paired measurements and controls](../exp/triton_parity/a100_review/README.md#shortlist-training-on-a100)

### Checked gather on A100

For a `[512, 2048]` FP32 input selecting 16 elements per row, OpenAssembler
took 3.20 µs forward and 8.70 µs backward. Inductor took 3.33 and 11.78 µs.
The shared-memory derivative lowered OpenAssembler's original 57.22 µs
backward time and preserved the addition order for duplicate indices.
For the `[64, 197, 64]` middle-axis case selecting 37 entries per column,
grouping eight neighboring coordinates reduced backward from 93.95 to
10.50 µs. PyTorch took 12.67 µs and Inductor took 14.21 µs. Selecting 131
entries per column took 22.02 µs with OpenAssembler, 19.33 µs with PyTorch
and 22.53 µs with Inductor. Tiny and cropped inputs still need tuning.
[Paired gather benchmarks](../exp/triton_parity/a100_review/README.md#checked-gather-and-its-dense-gradient)

### Compact index selection on A100

Models can pass a one-dimensional int64 index directly to `index_select` or
bracket indexing. For a `[512, 4096]` input and 128 picks, reusing the index
map reduced gradient latency from 710.91 to 38.02 µs. Inductor took 18.56 µs,
and both forward paths took 4.10 µs. The 29-row and odd middle-axis
gradient cases slightly beat Inductor in the same run. The zero-TOML training
case covers negative positions, duplicates, and replay with changed indices.
[Paired timings and verification](../exp/triton_parity/a100_review/README.md#compact-index-selection)

### Shared FP32 shortlists on A100

`Linear` followed by a shared index vector can evaluate only the requested
scores. For 256 rows, 16,384 output classes, 256 features and eight picks,
OpenAssembler took 9.86 µs. The direct Triton control took 12.29 µs and
Inductor with explicitly packed weights took 15.74 µs. The compact training
path keeps the upstream gradient on the shortlist for eligible shapes with
up to 512 picks. For `512×4096×512` and 512 picks, the new matrix tile
reduced packed inference from 73.73 to 56.06 µs. Direct Triton took 110.59 µs
and packed Inductor took 44.03 µs. Packing the input derivative reduced the
full SGD step from 785.14 to 365.69 µs in a separate paired run. Inductor
took 591.66 µs on the original graph and 153.77 µs with packed weights.
[Paired inference and training results](../exp/triton_parity/a100_review/README.md#packed-fp32-matrix-schedules-for-inference-and-training)

Fusing gradient expansion with plain SGD reduced the full 128-pick step
from 212.11 to 187.54 µs and the full 512-pick step from 348.91 to 339.49 µs
in paired runs with buffer reuse. The 512-pick packed Inductor control took
147.82 µs. First-step gradients and final weights matched the separate
OpenAssembler update bit for bit.
[Fused shortlist SGD measurements](../exp/triton_parity/a100_review/README.md#fused-shortlist-expansion-and-sgd)

### Mean squared error on A100

Tiling reduced the native FP32 loss on 262,144 predictions from 67.84 to
7.55 µs. Inductor took 16.00 µs and direct Triton took 5.89 µs. For the
512-pick shortlist, the full SGD step fell from 894.86 to 766.96 µs in a
paired replay with bitwise-equal gradients and final weights.
[Standalone and training measurements](../exp/triton_parity/a100_review/README.md#tiled-mean-squared-error)

### Convolution gradients on A100

For the large CNN Energy layer, the tuned FP32 weight gradient fell from
875 µs to 422 µs, with cuDNN at 517 µs in the same test. The selected
MobileNet depthwise input gradient fell from 726 µs to 49 µs. Large CNN Energy
training fell from 4.26 ms in the prior sweep to 2.79 ms in the gradient rerun,
with Inductor at 1.70 ms. Standard MobileNet training took 2.20 ms versus
2.80 ms for Inductor. Large MobileNet training took 6.65 ms versus 3.19 ms for
Inductor, after 7.89 ms in the prior OpenAssembler run. The new run checked
the running buffers and batch counts. Strided stem gradients still trail cuDNN.
[Kernel and training measurements](../exp/triton_parity/a100_review/README.md#convolution-gradients)

### Compact FP32 attention

Scaled dot-product attention accepts FP32 additive masks, including negative
infinity in directly supplied mask inputs. In eligible FP32 attention plans,
the score product applies scaling and skips fully masked causal tiles. The
grouped products read compact keys and values directly. A100 grouped-query
attention with eight query heads, four key/value heads and 128 tokens took
61.95 µs, down from 102.53 µs, with Inductor at 80.13 µs and the fastest
tested IEEE Triton tile at 51.71 µs. Four measured grouped shapes beat
Inductor. The compact path beat the fastest tested Triton tile on one of
the six attention shapes.

All three large model outputs matched the previous OpenAssembler bits.
Causal Decoder inference fell from 1.89 to 1.72 ms with Inductor at 1.29 ms.
Llama Mini LM and ViT Encoder also improved and remain behind Inductor. The
score and probability matrices remain materialized. In the separate current
ten-repository large inference run, all ten correctness gates passed. CNN
Energy and Geometric Attention beat Inductor. Llama Mini LM still had the
largest absolute gap at 4.31 ms versus 2.56 ms.
[Attention and full-model timings](../exp/triton_parity/a100_review/README.md#compact-fp32-attention)

### Dense FP32 inference tuning

On Modal A100, the selected dense convolution kernel for CNN Energy dropped
from 951 µs to 498 µs in a paired test. The `512×4096×1024` dense projection
dropped from 516 µs to 318 µs. The two kernels preserved the previous
OpenAssembler result bit for bit in those tests. Whole-model inference took
704 µs for CNN Energy and 1,196 µs for Residual Regression, with Inductor at
424 µs and 745 µs in the same rerun. All five inference cases and both training
cases passed their output or training-step checks. [Kernel and model measurements](../exp/triton_parity/a100_review/README.md#dense-fp32-kernels-and-model-rerun)

### December 14 convolution scaling

On Modal A100, native grouped convolution, direct depthwise forward,
specialized pointwise convolution and fused GroupNorm reduced MobileNet's
large inference median from 4.74 ms to 1.01 ms. Assigning one CUDA block per
channel for wide sums cut the large training step from
13.25 ms to 8.80 ms, compared with 3.55 ms for Inductor in that run.
Tile tuning and fused affine operations further reduced large inference
from 995 µs to 695 µs, with Inductor at 619 µs in the final run. Small and
standard inference measured 132 µs and 232 µs, and large training measured
7.89 ms versus 3.15 ms for Inductor. The training trace is dominated by
convolution gradients. [Measurements and correctness results](../exp/triton_parity/a100_review/README.md#convolution-and-normalization-tuning)

### Colab A100-40GB / CUDA 13.0 (December 7, 2026)

All six ML repositories (12 configurations) passed on A100 (`CUDA 13.0.88`,
`PyTorch 2.14.1+cu130`, `Triton 3.8.0`), µs per step (`Inductor / OA > 1`
means OA is faster):

```text
case                                  train OA / Inductor        ratio        inference OA / Inductor        ratio
residual_regression  small / standard 375 / 1796, 440 / 1750     4.79, 3.98   103 / 375, 138 / 387             3.63, 2.81
cnn_energy           small / standard 437 / 1803, 648 / 1963     4.13, 3.03   114 / 490, 143 / 519             4.31, 3.63
gated_forecaster     small / standard 526 / 2339, 533 / 2224     4.45, 4.17   100 / 345, 101 / 323             3.46, 3.19
causal_decoder       small / standard 1086 / 2936, 1744 / 3359   2.70, 1.93   147 / 506, 349 / 518             3.44, 1.49
geometric_attention  small / standard 433 / 1536, 516 / 1635     3.55, 3.17   108 / 360, 133 / 371             3.35, 2.79
ragged_recommender   small / standard 873 / 2672, 8566 / 3212    3.06, 0.37   332 / 449, 355 / 425             1.35, 1.20
```

Lowering FP32 `tiled_gemm` registers from 130 to 126 lifted `causal_decoder-standard`
inference above Inductor (`378 → 349 µs`, `1.49×`). The one slower measurement is
`ragged_recommender-standard` training (`0.37×`), whose deterministic token-order
`embedding_bag_grad` scans all 4,006 tokens per output row without FP32 atomics
(an unpromoted `atom.global.cas.b32` scatter backward in `compiler_exp/ragged_scatter/`
measured `4.02–4.04×`, `11.290 → 2.808 ms`, but was not integrated onto `main`).

### Earlier Modal A100 baseline & December 2 run

Five small ML repositories, each at two sizes, trained and run for inference on
one A100-40GB in the same worker as eager PyTorch and Inductor
(`exp/triton_parity/runs/final2-20261202T113816Z`, µs per step; ratio is
Inductor time ÷ OA time, so above 1 means OA is faster):

```text
case                                  train OA / Inductor        ratio        inference OA / Inductor        ratio
residual_regression  small / standard 256 / 1281, 379 / 1319     4.99, 3.48   78 / 279, 127 / 270            3.57, 2.14
cnn_energy           small / standard 352 / 1444, 586 / 1428     4.10, 2.44   85 / 382, 131 / 422            4.52, 3.22
gated_forecaster     small / standard 337 / 1531, 369 / 1595     4.55, 4.33   70 / 219, 77 / 218             3.13, 2.84
causal_decoder       small / standard 738 / 2033, 1583 / 2091    2.76, 1.32   124 / 385, 357 / 339           3.10, 0.95
geometric_attention  small / standard 327 / 1238, 489 / 1375     3.79, 2.81   78 / 265, 122 / 270            3.40, 2.21
```

Before this work (`baseline-20261202T095635Z`) OA was 0.07–0.86× of Inductor.
The gain came from shape-general kernels (no per-shape admission), CUDA-graph
replay with a forward fast path (causal_decoder forward enqueue 429 → 52 µs)
and on-device index checks. CUDA-graph replay matched direct launches bit for
bit in every case. `ragged_recommender` failed in the December 2 run (`EmbeddingBag`
was unsupported then) and has now been verified across variable-length batches.

## Kernel-level results

- **Generated FP16/BF16 GEMM** (`gemm` command): an exact table (`sm80_gemm_dispatch.json`)
  selects 36 measured policies and keeps the baseline for 8 of 44 contracts (`1.03–2.46×`
  over OA's own baseline across the audited 42+2 contracts). Same-source ptxas remains faster
  on all 42 audited contracts; the gap is extra address/control instructions and weaker overlap,
  not tensor work (see [SM80_NOTES.md](SM80_NOTES.md#performance-gap-to-ptxas)).
- **Rowwise softmax/LayerNorm** (`rowwise` command): five exact contracts use
  measured 2- or 8-warp CTAs (3–13% faster than the 4-warp reference); other
  shapes keep four warps.
- **Constant integer division**: proven multiply-high lowering; a division-by-7
  loop went from 0.629 to 0.464 ms.

## What OpenAssembler has

### Inputs and frontends
- **PTX**: scalar and restricted tensor PTX; bare/visible/weak entries; launch
  directives enforced at launch; scalar, pointer and 8/16-bit parameters.
- **Typed Python `@kernel`**: parsed without importing; fixed-width integer and
  FP32 arithmetic with Python floor semantics; `if`/`for`/`while`, `break`/
  `continue`, loop `else`, short-circuit and chained comparisons, early returns;
  Boolean values, parameters and byte-backed storage; `Array`s (also `f16`, `bf16`,
  `i8`, `u8`, `i16`, `u16` storage) and checked shaped `Buffer`s; 1-D and 2-D shared
  arrays and barriers; atomics (add incl. f32, max, min, exchange, CAS); full-warp
  shuffles, `laneid`, grid size; conditional expressions, tuple assignment, `**`;
  pure `@device` helpers (same file or local package); `Final` constants and static
  tuple loops; exact `sqrt`, approximate `exp`/`log`/`tanh`/`rsqrt`/`exp2`/`log2`,
  accurate `sin`/`cos`/`tan`/`erf`, `floor`/`ceil`/`trunc`/`round`, `math` constants.
- **CUDA C/C++**: nvcc to PTX with include paths, extra flags, entry selection,
  bounded local-header discovery (`OPENASSEMBLER=1` defined), and automatic
  PyTorch C++ extension `.cu` host-block isolation (`torch/extension.h` stub
  headers + `#if 0` masking with `#line` preserved); then the PTX route, which
  covers `expf`/`erff`/`floorf`/`fmodf`, `--use_fast_math`, shuffles, votes,
  `__syncwarp`, bit counts, integer atomics, `extern __shared__`, and
  `__half`/`__nv_bfloat16`/`int8` data.
- **PyTorch models**: CPU meta-backed FX capture (`OAFxTracer`) at exact shapes,
  zero-TOML and partial-TOML static discovery (including training mode,
  `DataLoader`/`Dataset`/dict batches, `dataclass`/`SimpleNamespace` configs,
  shapes/dtypes, loss, optimizer, LR schedule, `clip_grad_norm_`, and ergonomics
  flags from `train.py` without executing user code), CLI override flags,
  `inspect --preflight`, `init`, or an optional `[model]` table.

### Compiler backend
- **Instruction selection** over virtual registers with recorded ptxas sequences
  for division, reciprocal, square root, conversions and special cases.
- **Optimizations**: dead-code and copy elimination, local folding, four-way
  counted-loop unrolling, proven constant integer division/remainder.
- **Register allocation**: liveness, aligned pairs/quads, stable homes for
  guarded definitions, register and predicate spilling to local memory with
  pressure-aware ordering, static per-thread local frames.
- **Scheduling**: measured A100 stall latencies, scoreboards with
  write-after-read protection, F2I source protection, barrier issue gaps after
  shared accesses, `BSSY`/`BSYNC` reconvergence before CTA barriers (branches and
  per-thread loops), warp-synchronous shuffles.
- **Wide and special operations**: 64-bit select, low-64 multiply, 8/16/64-bit
  global and shared memory, vectors, 32-bit atomics (add, exchange, CAS, max/min,
  and/or/xor) with bounded ordering, full-warp shuffles with the lane-valid
  predicate, votes, warp sync, bit counts, dynamic shared memory, rounding-mode/
  FTZ/saturating FP32 arithmetic, 16-bit values (f16/bf16 conversion, f16 and
  f16x2 arithmetic, narrow integer widening), direct device functions and
  `--device-library` sources, binary64-correct literal and constant handling.
- **Tensor backend**: `cp.async` staging, paired `LDSM.x4` fragment loads,
  HMMA with protected dependencies (HMMA8/drain15), operand reuse hints,
  carry-linked address generation, XOR shared-memory swizzle, vector stores.
- **Encoding and container**: template/field-map SM80 encoder with range checks
  (new forms recorded from ptxas output by `tools/mine_forms.py`);
  ELF/`.nv.info` parsing, text replacement, exit-offset and register-count fixes;
  an ownership audit proving every executed section is OA-generated.

### Kernel generators and tuned policies
- **Tensor GEMM** (`gemm`): FP16/BF16 → FP32, 128×128 and 64×64 CTA tiles,
  two-stage stage-pair pipeline, fused bias/residual/ReLU epilogues, direct
  pointer homes, early pointer advance, copy-address reuse, Morton8 and
  grouped-N8 CTA order, load-next fragment schedule; an exact 44-contract
  dispatch table plus optional on-device autotuning (`--autotune local|modal`).
- **Rowwise** (`rowwise`): warp-per-row FP32 softmax and population LayerNorm
  with five measured CTA geometries.
- **Model kernels**: register-tiled FP32 GEMM for every shape (three tile sizes),
  implicit-GEMM convolution with split-K weight gradients, deterministic block,
  column, warp and embedding-gradient reductions, CTA-per-row softmax/LayerNorm
  for wide rows, pointwise and pooling kernels, FP16 tensor-core recipes with
  single or dual packing, and BF16 tensor-core recipes with padded operands.
- **Research generators**: AlphaTensor/Strassen low-rank matrix multiplication
  (`fastmm`).

### Model route
- **Operations**: see [MODELS.md](MODELS.md#supported-operations) (matrix
  products, grouped and depthwise Conv1d/Conv2d, grouped transposed convolution,
  pooling, ~20 activations
  incl. `inplace=True` SSA lowering, arithmetic with broadcasting and augmented
  ops, sin/cos, comparisons, casts, `where`, `masked_fill`, `tril`/`triu`, `F.pad`,
  `stack`/`repeat`/`repeat_interleave`, reductions, softmax,
  LayerNorm/RMSNorm/GroupNorm/InstanceNorm, BatchNorm in eval and training mode
  with running statistics,
  Dropout in eval or training via stateless Philox-4x32-10 `dropout = "rng"`,
  layout ops and `bool`/`i64` buffer slicing, embeddings, `EmbeddingBag`,
  `nn.MultiheadAttention`, SDPA with masked/causal/GQA, forward constants in
  `f32`/`i64`/`bool`, tuple/dict outputs with `output_key`/`output_index`, MSE
  and N-D cross-entropy with `ignore_index` and `label_smoothing`).
- **Custom kernels in the model**: `openassembler.ops.custom_op` or
  `[[model.custom_ops]]` pair a function, class method (`Class.method`), or
  `autograd.Function` with a Python, CUDA C (incl. auto-isolated PyTorch `.cu`),
  or PTX kernel; launch geometry and arguments from values, functions or
  signature/shape names; single- and multi-output backward kernels or derived
  gradients; per-op verification.
- **Training**: symbolic autodiff with branch accumulation and aliased
  parameters; SGD (momentum, dampening, Nesterov, decay, maximize), Adam, AdamW,
  AMSGrad, optional fused updates, learning-rate schedules, pure-OA global L2
  gradient norm clipping (`clip_grad_norm`); FP32, FP16 or BF16 matrix operands;
  unregistered custom `autograd.Function`s are refused unless
  `autograd_functions = "differentiate"` is set.
- **Runtime**: prepared launches, automatic per-phase CUDA graphs with scalar
  patching, guarded forward fast path, whole-step `cuda_graph` replay, on-device
  index/label checks, storage views and liveness-based buffer reuse, poisoned
  workspace guards.
- **State and deployment**: complete checkpoints, optimizer state snapshots,
  bounded KV-cache decoding with optional exact-length specialization,
  content-addressed bundle cache, deployment export, PyTorch autograd adapter.

### Verification
- PTX reference interpreter and functional SASS emulator (with a fitted
  tensor-core numeric model) compared bit for bit by `--verify`.
- Model `--verify` against a CPU reference for outputs, gradients, optimizer
  state and changed inputs; each custom kernel against its own reference; failed
  checks are printed with hints and saved with their first mismatch.
- `run --spec` with a `reference` checks standalone kernels on the GPU against an
  independent (NumPy) implementation.
- Every model kernel checked three ways (interpreter, SASS, poisoned SASS) in the
  test suite; 5,677 passed, 6 skipped on A100 CUDA 13.0 (`4,945` collected locally
  without PyTorch/CUDA tools).

### Tooling and workflow
- CLI and interactive shell with completion: `inspect` (incl. `--preflight` and
  `--discovery-assistant local|nemotron|hybrid`), `init` (incl.
  `--discovery-assistant` and `--scaffold-kernels`), `compile`, `run`, `cnr`
  (incl. `--progress auto|rich|plain|quiet`, `--discovery-assistant`, and
  `--skip-verify-replay`), `spec` (incl. `--with-reference`), `gemm`, `rowwise`,
  `verify`, `status`, `update` and research commands. Live `@@OA_STAGE@@` stage
  checklists stream to `stderr` across local, SSH, and Modal builds without
  polluting `--json` `stdout`.
- Local, SSH and Modal execution with per-job watchdogs and fault isolation;
  remote builds that ship the installed compiler; per-stage budgets.
- One `compile REPO` builds and verifies a model (zero-TOML or configured) and
  all repository kernels (including custom-op cubins in `deployment_files()`);
  `run`/`cnr REPO --spec` launch them; `spec` drafts launch specs + optional
  `reference.py`; `inspect --preflight` warns about `ADAM_ZERO_GRAD_BIAS_TRAP`,
  unregistered `autograd.Function`, undecorated, Numba and Triton kernels, and
  hard blockers; the Modal worker installs the model's required third-party
  imports while skipping optional `try/except ImportError` and GPU-only packages.
- Repository discovery, mirrored output trees, manifests with source hashes,
  writer locks, atomic publication, parallel source builds, failure reports,
  launch specs, recorded per-source build flags, compile and profiling
  attribution.
- Homebrew install, automatic formula publishing on every push to `main`, and
  `openassembler update` for Homebrew and Git installs.

## What is left to do

### Performance
- Large FP32 GEMM still trails cuBLAS. The tuned `512×4096×1024` projection
  took 318 µs in OA and 270 µs in cuBLAS. The `512×1024×4096` projection took
  499 µs and 253 µs. The training traces still spend most of their time in
  dense kernel gradients. [A100 measurements](../exp/triton_parity/a100_review/README.md#dense-fp32-kernels-and-model-rerun)
- The tiled `EmbeddingBag` gradient speeds up standard training. Its
  work still scales with the number of vocabulary tiles and tokens.
  Measure larger vocabularies and skewed bags before adjusting dispatch.
  Inference still validates index and offset tensors on the host.
- The tensor GEMM is slower than same-source ptxas on all 42 measured contracts:
  too many address/control instructions and weak overlap. A general tensor
  dependency scheduler exists only as an experiment.
- Tuned native tensor GEMM policies cover measured contracts. The FP32
  convolution and projection rules cover measured shape ranges. Untuned
  shapes use the reference policy.
- Attention materializes the score and probability matrices. The compact FP32
  products fuse score scaling and avoid expanding keys and values in forward.
- Whole-model fusion and cost-based scheduling remain open. The existing
  compiler fuses specific patterns and still launches many small kernels.
- Removing unused scalar scheduler work reduced code-generation time by
  4–7% on three measured kernels with identical SASS.
  [Compile samples](../exp/triton_parity/a100_review/compiler-timings.json)

### Model coverage
- General mutable buffers beyond the supported running state and RNG contracts.
- General scatter, Boolean mask indexing, and indexing with multiple tensor indices. Data-dependent control flow
  (`while` loops and runtime tensor-value `if`).
- `nn.MultiheadAttention` `bias_k`/`bias_v`/`add_zero_attn`; non-constant
  `F.pad` modes; cross-entropy class weights and additional loss functions;
  embedding padding/max-norm/sparse options; parameter groups; higher-order
  autograd.
- General AMP policies and FP16/BF16 model input, activation and output storage.
- Dynamic shapes (each plan has fixed shapes; several batch sizes need several builds).
- Grouped convolution uses a single native launch for each forward or gradient
  operation, plus a reduction when weight gradients use split-K. Further
  work includes channels-last layouts and wider mixed-precision coverage.
- Custom kernels are not fused or run under whole-step CUDA-graph replay of
  non-default optimizers.
- Non-default optimizers, `lr_schedule`, `dropout = "rng"`, `clip_grad_norm`,
  and `EmbeddingBag` under whole-step CUDA-graph replay; `EmbeddingBag` index
  checks still synchronize with the host.
- Distributed and multi-GPU training; paged KV cache and serving; running
  arbitrary host training scripts.

### Kernel languages
- Python: classes, general calls and libraries, runtime containers, recursion,
  f16/f64 scalar arithmetic, dynamic `range` steps.
- CUDA C / PTX: `double` arithmetic, the precise `sinf`/`cosf` slow path (needs
  initialized global tables and 64-bit local addressing), `printf`, `wmma`,
  aggregate parameters, all memory-ordering and atomic widths, partial-warp
  collectives, a real call ABI and cross-module device linking, broader tensor
  and async-pipeline forms.
- Memory safety: runtime bounds, initialization and race checking. The emulator
  does not model warp divergence at barriers or memory latency, so such hazards
  only show on hardware (see SM80_NOTES.md).
- Build graphs: full CMake/project build resolution and host launch rewriting.

### Platform
- Architectures beyond SM80 (each needs its own encoding and hardware evidence).
- Independence from ptxas for the ELF container and from nvcc for CUDA parsing.
- Broader independent application tests and full-workload comparisons that
  include compile time.

## Recent history

| Date | Change |
|---|---|
| Dec 7 | Genuine A100 + CUDA 13.0 validation & fixes: ELF ABI v8 `cuda_sm` support (`(e_flags >> 8) & 0xFF`), `cvt.f32.f16` (`HADD2.F32`) fixed-latency hazard fix (`var_lat=False`), HMMA `±inf` overflow (`>= 2^128`) & 104/104 special-value bit-exactness in `emu/tensor.py`, full 42-pair `hw_latency.json` A100 sweep, dynamic `tokens` parameter for variable-length `EmbeddingBag` (`12/12` `triton_parity` pass), FP32 `tiled_gemm` epilogue recompute lowering registers `130 → 126` (`-19.3%` on `516×4096×192`, `causal_decoder-standard` infer `1.49×` Inductor), `5,677 passed / 6 skipped / 0 failed` on A100 |
| Dec 5–6 | Zero-adaptation ML repo workflow: meta-backed `OAFxTracer` (shape arithmetic, optional kwargs via `concrete_args`, PyTorch ≥ 2.13 `Function.apply`), `nn.MultiheadAttention`, SDPA GQA (`enable_gqa=True`), stateless Philox-4x32-10 `dropout = "rng"`, `allow_inplace = true` SSA lowering, `F.pad`/`tril`/`triu`/`stack`/`repeat`/`repeat_interleave`/`arange`/`cast`, `bool`/`i64` buffers & slicing, N-D cross-entropy with `ignore_index` & `label_smoothing`, pure-OA `clip_grad_norm`, tuple/dict `output_key`/`output_index`, `factory_config` (`dataclass`/`SimpleNamespace`), `prepare = "auto_cpu_fp32"`, zero-TOML & partial-TOML training/DataLoader discovery + `compile`/`cnr` CLI override flags, multi-output custom-op backward & method `[[model.custom_ops]]`, automatic PyTorch C++ extension `.cu` host-block isolation (`cppfront`), `inspect --preflight` (`ADAM_ZERO_GRAD_BIAS_TRAP`, blockers, live CPU FX check), minimal `init` (`--backend`, `--scaffold-kernels`), `spec --with-reference`, `cnr --skip-verify-replay`, and `deployment_files()` custom-kernel cubin packaging fix |
| Dec 3 | Custom kernels called from models (`custom_op`, `[[model.custom_ops]]`), per-op verification and failure reports; norms, Conv1d, grouped conv, training BatchNorm, masks/`where`/`masked_fill`, sin/cos, forward constants, LR schedules; Python kernel math library, f16/bf16/int8 storage, shuffles, float atomics; CUDA C fast math, warp intrinsics, atomics, dynamic shared memory, half/int8; loop-before-barrier reconvergence fix; one-build workflow, checked launch specs, `spec`, `update` |
| Dec 2 | Shape-general GEMM/conv/reduction kernels; CUDA graphs and forward fast path; device-side index checks; pointwise, pooling, eval BatchNorm/Dropout, wide rows; `EmbeddingBag` merged from main |
| Nov 28 | Graph algebra and indexing for the whole-stack corpus: sub/div/neg/square/sqrt/rsqrt, SiLU, chunk/split, basic indexing, large-vocabulary cross-entropy |
| Nov 26 | FP32 Conv2d training; Boolean kernel storage (byte-backed arrays, buffers and shared memory) |
| Nov 24–25 | Typed Python: Boolean values/parameters/helpers, narrow (8/16-bit) parameters, condition chains, loop `else`, helper return paths, static `Final` values and tuple loops, local-package helpers; PTX/CUDA: 64-bit select, low-64 multiply, device functions and `--device-library` |
| Nov 23 | Register/predicate spilling with pressure-aware ordering; static local storage; full-warp shuffles; shared 8/16/64-bit memory; typed literals; bounded decode specialization; complete checkpoints |
| Nov 19–21 | Semantic-acceptance repairs (saturation, FTZ); masked/causal attention, embeddings, cross-entropy, Adam/AdamW, broadcast matmul, sigmoid and reductions |
| Nov 11–15 | 42-contract GEMM dispatch table; FP16 BMM/attention; automatic model discovery; Homebrew install |
| Nov 12 | Native model route: CPU FX capture, autodiff, OA kernels, MSE and SGD |

## Known gaps

The original 51-item review is tracked in
[compiler_exp/gap_closure/gap-register.json](../compiler_exp/gap_closure/gap-register.json).
"Partial" means a bounded, validated subset exists; it is not a general capability.

| Gap | Area | State |
|---|---|---|
| G01 | Exact-division verification counterexample | Resolved |
| G02 | Full semantic conformance beyond the scalar contract ledger | Partial |
| G03 | Python types and numerics | Partial: f16/bf16/8/16-bit storage; no f16/f64 scalar arithmetic |
| G04 | Reusable Python functions and library calls | Partial: static pure helpers only |
| G05 | Python objects, containers, compile-time programming | Partial: `Final` numbers and tuples |
| G06 | Unrestricted Python control flow | Partial |
| G07 | Tensor/view/layout API for kernel arrays | Partial: checked shaped buffers |
| G08 | Python GPU primitive vocabulary | Partial: atomics (incl. f32 add, max/min), shuffles, barriers, math library |
| G09 | Memory safety and shared-memory initialization checks | Partial |
| G10 | PTX parameter ABI and module grammar | Partial |
| G11 | Scalar arithmetic/types/modifiers of general CUDA PTX | Partial: rounding/FTZ/SAT FP32, bit-exact FP32 sign copy, f16/f16x2 and 16-bit values. FP64 arithmetic remains open. |
| G12 | Memory widths and vector forms | Partial |
| G13 | Address spaces and module storage | Partial: static local frames, dynamic shared memory; no initialized globals |
| G14 | Atomics, reductions and memory ordering | Partial: 32-bit add/exch/CAS/max/min/and/or/xor, bounded scopes |
| G15 | Warp/block collectives | Partial: full-warp shuffles, votes, warp sync |
| G16 | Device calls and cross-module linking | Partial: static specialization, no call ABI |
| G17 | Register/predicate spilling | Partial: bounded spilling |
| G18 | Tensor instruction and async-pipeline coverage | Open |
| G19 | Architectures beyond SM80 | Open |
| G20 | Independence from NVIDIA's container/toolchain | Open |
| G21 | Framework operator coverage | Partial. Native FP32 `argmax` and `argmin` return int64 indices for a static axis or the whole tensor. Batched and unbatched grouped convolution includes `ConvTranspose1d` and `ConvTranspose2d` with static output sizing and first-order gradients. Three-dimensional convolution and additional selection operators remain open. [Model operators](MODELS.md#supported-operations) |
| G22 | Dynamic control flow and shapes in models | Open: static shapes per plan (meta-backed FX tracer resolves static `x.size()` / optional kwargs) |
| G23 | Model dtypes and AMP | Partial. FP16 and BF16 matrix modes round operands with FP32 accumulation and storage. The compensated TF32 mode uses TF32 part products for selected forward linear projections and FP32 backward kernels. General autocast, FP16/BF16 activation storage and dtype propagation remain open. Qualify reduced-precision policies end to end with representative inputs and workload-specific tolerances. |
| G24 | Arbitrary strides, aliases and mutation | Partial: `allow_inplace = true` lowers inplace activations and `+=`/`-=`/`*=`/`/=` in SSA form |
| G25 | Broadcast batched matmul | Resolved for rank 2–4 `matmul`; `bmm` needs equal batches |
| G26 | Resource bounds excluding large ML shapes | Mostly resolved: any shape up to 2^28 elements per tensor |
| G27–G28 | Attention features and materialized score matrices | Partial. FP32 inference with one to four query rows reads compact grouped keys and values, keeps tile scores in shared memory, and combines tile statistics after scanning the cache. It covers Boolean and additive masks and causal attention. Longer-query attention and the training path still use global score and probability buffers. [A100 measurements](../exp/triton_parity/a100_review/README.md#fused-short-query-attention) |
| G29 | General gather/scatter | Partial. Dense `torch.gather`, `index_select` and bracket selection of one int64 vector support any fixed axis, full int64 device bounds checks, and deterministic FP32 backward. General scatter, Boolean mask indexing and selection with multiple tensor indices remain open. [Model operators](MODELS.md#supported-operations) |
| G30 | Embedding-gradient and reduction scaling | Partial. Large dense bag gradients use tiled accumulation in token order. Larger vocabularies, long bags and skewed indices need additional dispatch evidence. |
| G31 | Loss functions | Partial: MSE and N-D mean cross-entropy with `ignore_index` and `label_smoothing` |
| G32 | Higher-order / external autograd | Open |
| G33 | RNG, training dropout, mutable buffers | Partial. Training BatchNorm updates running mean, unbiased variance and batch count with fixed or cumulative momentum. Training dropout uses checkpointed Philox-4x32-10. General buffer mutation remains open. |
| G34 | Optimizer families and options | Partial: SGD variants, Adam, AdamW, LR schedules; no parameter groups |
| G35 | Complete application checkpoints | Partial: owned native program state |
| G36 | Adaptive/indexed training under CUDA-graph replay | Partial: indexed and CE plans replay; non-default optimizers and ragged plans run direct |
| G37 | Synchronizing host index validation | Mostly resolved: device-side for embeddings and CE; ragged bags still check on the host |
| G38 | Distributed / multi-GPU training | Open |
| G39–G41 | KV decode variants, paged cache, serving | Partial. Fused FP32 short-query attention supports grouped heads and fixed cache shapes. The zero-TOML decode test appends a token and verifies both the attention output and updated cache on A100. Paged cache and dynamic serving remain open. [Decode verification](../exp/triton_parity/a100_review/README.md#fused-short-query-attention) |
| G42 | Real build and dependency graphs | Partial: recorded per-source flags and hashes |
| G43 | Custom ops inserted into models | Partial: `custom_op` / `[[model.custom_ops]]` with Python, CUDA C (incl. auto-isolated PyTorch `.cu`), and PTX kernels, methods (`Class.method`), single- and multi-output backward kernels or derived gradients |
| G44 | Host orchestration | Open |
| G45–G46 | General scheduling/cost models and whole-model fusion | Partial. Measured SM80 tile selection covers dense FP32 convolution, its gradients, `Linear`, wide eval normalization, and the BF16 `512×1024×4096` GEMM shape. Eligible FP32 shortlists skip unselected projection outputs. Shared shortlists can fuse selection into the projection or pack the selected weights once. Gather backward groups neighboring coordinates and uses a separate schedule for wide last-axis rows. `index_select` gradients can reuse a compact bitmap across fibers. BF16 transposed packing combines conversion and transposition. Normalization fuses broadcast affine work. General scheduling and fusion across the full graph remain open. |
| G47–G48 | Compile and per-kernel profiling attribution | Partial |
| G49 | Full-workload comparisons | Partial. The broader branch sweep includes cold builds and larger cases. Serving workloads, deployment boundaries and optimized comparator configurations still need repeatable measurements. |
| G50 | Independent test breadth | Partial. The selectable A100 gate covers 23 zero-TOML cases, including masked grouped-query decode with a cache append, a masked token router with int64 index reductions, additive attention masks with gradients, supplied masks and labels, transposed convolutions, BatchNorm running state, BF16 and compensated TF32 training with matrix-shape tails, gather and index-selection training, and per-row and shared shortlist inference and training. Packed shortlist training includes an odd feature dimension and signed duplicate indices. It needs additional independently authored projects and explicit GPU integration coverage in CI. |
| G51 | Stale rejection and nondeterministic sampling in regressions | Resolved |
| G52 | Memory safety for generated operators | Partial. A100 memory checks cover FP32 GEMM final tiles and shifted operand pointers, BF16 batched transposes and the tuned long-K GEMM, grouped, depthwise and split-K convolution, wide reductions, ragged gradients, and gather and index selection with invalid int64 indices. The selected input and weight gradients also have hardware checks for partial tiles and dense fallback with nonfinite values. Extend hardware checks to additional layout tails and larger shape grids. This covers graph-generated code alongside the source-language checks in G09. |
| G53 | Representative input batches for repository compilation | The CLI accepts matching `--example-batch` archives for compilation and replay, including correlated inputs and training targets. An unchanged repository passed inference and labeled training on A100. Each compiled plan uses fixed shapes. See the [repository guide](ML_REPO_GUIDE.md#e-input-data-and-what-training-means-here). |
| G54 | Reproducible performance acceptance | Partial. The [ten-repository runner](../exp/full_ml_benchmark/README.md) runs from `main` and records failed cases, cold compile times and warm timings. The [BF16 comparison](../exp/triton_parity/a100_review/README.md#bf16-packing-and-matrix-tiling) includes conversion, padding and cropping in the linear timing. The shortlist comparison covers a full SGD step with matching updates. The [attention comparison](../exp/triton_parity/a100_review/README.md#compact-fp32-attention) includes direct Triton, Inductor and full models. Extend paired tests to automated acceptance, transfers and serving workloads. |
| G55 | Assisted discovery for complex repositories | Partial. Live `@@OA_STAGE@@` stage checklists (`--progress auto\|rich\|plain\|quiet`) stream across local, SSH, and Modal builds, and the 3-gate compiler-grounded discovery harness (`--discovery-assistant local\|nemotron\|ollama\|hybrid`, full 33-field allowlist, deterministic micro-repair, 3-round CEGIS, content-addressed cache, and `OPENASSEMBLER_PREFLIGHT_MAX_PARAMS` CPU memory guard) is evaluated across three suites: (1) on a 21-repo held-out corpus (`17` solvable, `4` negative/security), real offline `local_ml_cegis` (Method 1, trained on a disjoint 54-repo synthetic set + real CPU FX preflight) recoveries (`15/17` / `88.2%` full contracts, `0/21` incorrect, `4/4` Group C rejections, `3.78 ms` warm cache) vs. `deterministic_baseline` (`1/17` / `5.9%`), while under the simulated LLM fault/truncation/injection profile + real CPU FX preflight, `raw_nemotron_legacy` admitted `12/21` (`57.1%`) incorrect proposals (`5/17` recovery) vs. `nemotron_harness_cegis` **`17/17` (`100.0%`)** (`+41.2%` repair lift, `0/21` incorrect) and `hybrid` **`17/17` (`100.0%`)** (`-63.0%` API calls, `0/21` incorrect, `4/4` Security Gate 1 blocks); (2) in a 7-case on-device Ollama (`nemotron-mini:4b`) experiment, the harness recovered `5/5` resolvable contracts (`4.34 s` / `6.19 s`), abstained `2/2`, and verified two Modal A100 builds; (3) across a read-only audit of `testcases/01`–`10`, zero-TOML `local` discovery recovered `5/5` on `01`–`05` while automating nested YAML `Model(cfg)`/`Model(cfg["model"])` binding, `*Loss` module filtering, `5/5` CUDA extension wrapper pairings, memory-guarded `~2.92B`-param protection on `06`, and separated `host_notices` vs. model blockers (`09` catching `forward_flow` + `rvq_op.py`, `10` catching `Conv3d`/`rfftn`/`irfftn`/`index_add_`) across `06`–`10` (`--live-nemotron` across all 17 held-out repos and lowering `Conv3d`/`fft`/`grid_sample`/`einsum`/`cdist` remain open). [Discovery harness & audit](DISCOVERY_HARNESS.md) · [Harness evaluation](../compiler_exp/discovery_harness/README.md) · [Ollama measurements](../exp/model_discovery/README.md) · [Workflow](ML_REPO_GUIDE.md#assisted-model-discovery) |
| G56 | Compensated TF32 projection performance and accuracy | Partial. A100 supports dense TF32 MMA and opt-in forward selections. Extend numerical checks to wider value ranges and reductions beyond 1,536. Reduce packing and output conversion costs, measure fused bias on expanding projections, and compare each proposed selection with FP32, direct Triton and Inductor. [Projection measurements](../exp/triton_parity/a100_review/README.md#compensated-tf32-projections) |
| G57 | Shared shortlist derivatives and updates | Partial. Eligible A100 plans compute derivatives for up to 512 picks without allocating the full upstream gradient. Large input derivatives use a packed FP32 matrix product. Plain SGD can write the full gradient and update weights in one pass. Cross-check other optimizer states and reduce the remaining performance gap with packed Inductor. [Shared shortlist measurements](../exp/triton_parity/a100_review/README.md#fused-shortlist-expansion-and-sgd) |
| G58 | Evidence for each supported operator | Partial. The [bundle audit](../tools/model_operator_evidence.py) records lowered operators, shapes, dtypes and phases and matches saved verification launches to the native artifacts. The [index reduction cases](../exp/triton_parity/a100_review/README.md#fp32-index-reductions) pair capture and launch evidence with exact PyTorch results and Compute Sanitizer. Extend the inventory across independently authored repositories and link every public operator and layout to its tests. |
| G59 | Large MSE reductions | Resolved for native FP32 MSE. The compiler divides outputs with at least 16,384 elements into independently reduced tiles. Verification covers shifted storage, odd tails and nonfinite values. Paired SGD replays check loss accuracy, bitwise gradients and final parameters. [A100 MSE measurements](../exp/triton_parity/a100_review/README.md#tiled-mean-squared-error) |

### What needs to close for SM80 repository use

| Goal | Relevant gaps | Acceptance evidence |
|---|---|---|
| Compile a representative repo with minimal adaptation | G21–G35, G42–G44, G50, G53, G55, G58 | Build and replay unchanged training and inference fixtures. Record source modifications, TOML overrides, observed graph breaks, and unsupported operators. Check actual outputs, gradients and mutable state across input variants. |
| Validate generated kernels and custom CUDA/PTX | G02–G18, G51–G52 | Cover the admitted op, type, modifier, ABI and memory forms with independent oracles. For source-language expansion, prioritize instructions seen in real repositories and reproduce their behavior from source through CUDA launch. |
| Reach A100 inference and training performance targets | G26–G30, G36–G41, G45–G49, G54, G56–G57, G59 | Compare matching workloads and precision, with paired timings, full correctness, kernel ownership and clear failure attribution. Include large and tail shapes, and record input transfers, launch overhead, compilation and warm execution separately. |
| Support a new execution platform or toolchain | G19–G20, G38 | Add dedicated tests for a new SM architecture, multi-device training or standalone ELF generation when that target enters scope. Existing single-device A100 results apply to that device family. |

## Next priorities

1. **Expand large-shape correctness.** Trace the source of ViT's near-zero
   gradient differences before the first AdamW update. Extend hardware memory
   checking to more batched matrix and layout tails. Keep CUDA faults and
   tolerance failures visible in the performance grid.
2. **Recover end-to-end inference performance.** Profile the remaining
   normalization and convolution work at large image batches. Measure the
   complete step after each change. Extend the same approach to large linear
   projections and materialized attention. Compare vendor libraries on matched
   operations and Inductor/Triton on matched graphs. Include batch-one decode,
   prefill at several context lengths and tail shapes.
3. **Reduce repo adaptation.** Use representative batches to exercise
   unchanged repositories and prioritize dtype propagation and autocast, guarded multi-shape
   specialization and advanced indexing.
   Record the exact CLI flags, TOML entries or source edits each case needs.
   Evaluate assisted discovery against known contracts in real repositories.
4. **Finish ragged performance and measure hardware coverage.** Add device
   validation for complete int64 offsets and indices, including empty and
   invalid batches. Verify that a failed training batch cannot update state.
   Measure large vocabularies, long and short bags, repeated indices, and
   fixed-address versus changing-address inference.
5. **Scope platform work to a separate milestone.** Keep G19, G20 and G38
   visible as platform expansion. A second GPU architecture, standalone cubin
   production and distributed training each need their own device, workload
   and correctness gates. SM80 single-device inference can progress while
   those remain open.
