# A100 benchmark branch review

Both local benchmark branches point to `94003b8ae80c`. The additional scripts and
results are local files in the `openassembler_performance_benchmark` worktree.
The reviewed files include `exp/full_ml_benchmark/repo_audit.md`,
`results/repos/repos_results.json`, `results/repos/processes_results.json`,
`results/ops/summary.json` and the prototypes in `exp/perf_research/`.

The repository sweep used an A100-SXM4-40GB, CUDA 13.0, PyTorch 2.14.1+cu130 and
Triton 3.8.0. It used FP32 with TF32 disabled. It records cold-compile measurements
from isolated processes and repeated steady-state timings. The composite-process
sweep passed 34 of 36 OA cases. OpenAssembler was slower than Inductor on all
six large composite inference cases. The repository sweep passed 54 of 60 OA
cases. The combined operator run passed 257 of 397 cases, and the isolated
layout, training-op and standalone-kernel reruns passed 22/30, 35/37 and
6/11 respectively. The operator failure total includes contaminated CUDA
contexts, comparator failures and genuine compiler gaps. Some stochastic
training checks verify finiteness and deterministic eval parity, with a
separate OA Philox reference for dropout.

## Benchmark issues found in the review

The standalone operator harness in `exp/full_ml_benchmark/ops/common.py`
checks for a PTX header with `body.lstrip().startswith(".version ")`.
Some nvcc outputs begin with comments before the version directive. The
harness adds a second header in that case, and ptxas stops at the later
`.version 9.0`. A same-source comparison needs to preserve nvcc's generated
module byte-for-byte, including its leading comments.

The same harness loads modules into a CUDA context shared by several cases.
An illegal address can leave that context unusable for later launches. Run
individual operator cases in fresh worker processes so a failure appears on the
case that triggered it. Preserve each attempted row with its failure stage,
including rows that never reach timing. For deployment comparisons, run plain
and CUDA-graph timing for all candidates that support the same execution
boundary and report optimized Inductor settings independently.

## Follow-up measurements

The `OA-test-a100` Colab session ran the existing whole-stack worker on
`ragged_recommender` at standard scale. Each run validated three training
steps, including complete outputs, gradients, weights, AdamW state and guard
buffers. Each row below is a separate worker invocation on the same identified
A100 and uses the median synchronized wall time over 15 randomized comparison
samples of three resident-input steps. The timings include host validation and
dispatch. The Inductor arm compiles the model and its backward while Python
dispatches its optimizer. The difference between Inductor medians reflects run
variation, so use the comparator from the same invocation for parity.

| Training configuration | OA | Eager | Inductor | Inductor/OA |
|---|---:|---:|---:|---:|
| Baseline, scalar token scan | 8.286 ms | 2.214 ms | 2.539 ms | 0.31× |
| Tiled deterministic gradient | 2.552 ms | 2.121 ms | 2.438 ms | 0.96× |

The tiled kernel improves OA's median by 3.25×. Each lane owns a gradient
column in its tile and adds contributions in ascending token order. This
keeps duplicate accumulation deterministic. The candidate's inference timings
were 347 µs OA, 226 µs eager and 404 µs Inductor. Forward still validates
ragged inputs on the host. The earlier warp-ballot candidate failed gradient
checks on the A100 after passing the emulators, so the timing table uses the
simpler loop that passed the GPU gate.

On a Modal A100 with CUDA 12.8.1 and PyTorch 2.7.1+cu128, the patched worker
measured 2.212 ms OA and 1.748 ms Inductor for training, and 252 µs OA and
241 µs Inductor for inference. All three candidates passed the checks.
[Modal timing samples](modal-results.json)

To reproduce with PyTorch and the CUDA toolkit on an A100, run before and after the
change in separate directories.

```sh
PYTHONPATH=. python exp/model_perf/whole_stack_source/gpu_worker.py \
  --repo ragged_recommender --scale standard --out /tmp/oa-ragged
PYTHONPATH=. PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer \
  --tool memcheck --error-exitcode 2 python exp/triton_parity/a100_review/check_kernels.py
```

The second command checks FP32 GEMM with aligned and partial K tiles and compares
ragged gradient values with an independent token-order reference. It includes
empty bags, duplicate indices, row and column tails, variable token counts and
workspace poisoning.

## Large-model regression rerun

The performance branch's repository harness was rerun on a Modal
A100-SXM4-40GB with CUDA 12.8.1 and PyTorch 2.7.1+cu128. All three MobileNet
inference shapes passed after the BatchNorm capture fix. This baseline still
expanded grouped convolution into separate work for every group.

| MobileNet case | OpenAssembler | Inductor | Inductor / OA |
|---|---:|---:|---:|
| Small inference | 551 µs | 429 µs | 0.78× |
| Standard inference | 1,544 µs | 537 µs | 0.35× |
| Large inference | 4,739 µs | 690 µs | 0.15× |
| Large training | 32.60 ms | 3.18 ms | 0.10× |

The large MobileNet training case also passed after the GEMM bounds fix.
The large Llama-style training case passed in OpenAssembler and eager PyTorch.
The Inductor arm exceeded the runner's correctness tolerance, so that case
has no Inductor timing comparison. Large ViT training passed 396 of 414 OA
checks. The first reported differences are in AdamW-updated parameters in step
one, with absolute differences up to 8.65e-5 among the first five failures.
The numerical gate remains open. [Model regression results](model-regression-results.json)

## Grouped convolution and wide reductions

The same MobileNet fixture ran on Modal A100-SXM4-40GB with CUDA 12.8.1,
PyTorch 2.7.1+cu128 and Triton 3.3.1. Each configuration used FP32 with TF32
disabled, three warmups and nine samples in randomized candidate order.
Times are median CUDA-event durations per resident-input step. Inductor's
times in this table come from the same invocation as the final OA column.

| MobileNet case | Baseline OA | Grouped and depthwise OA | Final OA | Inductor | Inductor / final OA |
|---|---:|---:|---:|---:|---:|
| Small inference | 551 µs | 234 µs | 151 µs | 467 µs | 3.10× |
| Standard inference | 1,544 µs | 766 µs | 291 µs | 563 µs | 1.94× |
| Large inference | 4,739 µs | 2,995 µs | 1,006 µs | 610 µs | 0.61× |
| Large training | 32.60 ms | 17.30 ms | 13.25 ms | 2.99 ms | 0.23× |

The compiler lowers groups together and uses a direct spatial kernel for
small depthwise filters. The first hardware profile still showed 1.96 ms in
two GroupNorm reduction kernels in large inference. The final implementation
fuses the normalization within each row, uses a whole block for wide
contiguous sums, and specializes unit-stride zero-pad 1×1 convolution. Large
inference fell from 83 launches in the grouped-only run to 65. Its largest
single kernel was a 126 µs wide-row normalization. Several convolution
kernels still account for much of the remaining GPU time. The largest
remaining training reduction accounted for 4.46 ms across 12 launches.

All four cases passed their correctness checks, including 168 OA checks on
large training, and the OA trace audit reported zero vendor compute launches.
Compute Sanitizer passed 34 cases with zero errors. This includes 16
convolution cases spanning grouped, depthwise, pointwise and split-K
gradients, plus two wide sums. All six zero-TOML repository integrations
passed. An unchanged unbatched grouped Conv2d with asymmetric
`padding="same"` also passed public CLI preflight, compilation and replay.
[Timing samples, checks and profiles](convolution-scaling-results.json)

To rerun the table, use the original performance worktree's local
`exp/full_ml_benchmark/` sources. Run from a directory outside both worktrees
with the compiler revision under test first on `PYTHONPATH`.

```sh
PYTHONPATH="$OA_CHECKOUT:$BENCHMARK_CHECKOUT" \
  python -m exp.full_ml_benchmark.repos.bench_repos \
  --repos mobilenet_depthwise --scales small standard large --modes inference \
  --samples 9 --warmups 3 --out-dir /tmp/oa-mobilenet-inference
```

For training, use `--scales large --modes training` and a separate output path.

## Wide channel reductions

An additional A100 run used one CUDA block per channel for wide sums over batch
and spatial axes, as used by training-mode BatchNorm and affine gradients. In
large MobileNet training, the hottest channel reduction fell from 4,465 µs to
505 µs over 12 calls. The median whole step fell from 13.25 ms to 8.80 ms,
with Inductor at 3.55 ms in the latest invocation. All 168 OA checks passed.
The three inference medians were 153, 287 and 995 µs, with Inductor at 451,
525 and 600 µs respectively. The latest memory check passed 36 cases with zero
errors, including two strided channel sums.
[Timing samples and profiles](convolution-scaling-results.json)

The large training profile now spends most of its time in convolution
gradients. The two most expensive input gradients each took about 1.16 ms.

## Convolution and normalization tuning

A separate A100 run measured the generated kernels at the convolution and
GroupNorm shapes used by the MobileNet fixture. Each candidate passed a
PyTorch CPU reference before timing. The timer used nine randomized samples
of a CUDA graph containing 40 repeats of the same kernel. These times
exclude Python launch overhead and use resident inputs.

| Large inference kernel | Current | Fastest tested candidate | Candidate time |
|---|---:|---|---:|
| Stride-2 stem convolution | 38.27 µs | 64×64 GEMM tile | 21.71 µs |
| First 1×1 convolution | 59.72 µs | 64×64 GEMM tile | 47.03 µs |
| Second 1×1 convolution | 77.59 µs | 64×64 GEMM tile | 36.61 µs |
| GroupNorm with 55,296 values per row | 100.92 µs | 1,024 threads per row | 66.12 µs |

The small convolution shapes already used the fastest tile in the sweep.
The standard shapes favored 32×32, and the three large shapes favored 64×64.
[Raw kernel timings](convolution-tile-results.json)

```sh
PYTHONPATH=. python exp/triton_parity/a100_review/bench_convolution_tiles.py \
  --out /tmp/oa-convolution-tiles.json
```

## Scalar compile time

Removing unused instruction classification from the scalar scheduler reduced
median Python code-generation time on the local machine. Both revisions consumed
identical PTX, and all emitted SASS words matched. Each sample averaged seven
warm calls to `generate(..., "sm_80", "opt")`. Seven paired process runs used
randomized order. These measurements cover instruction selection, allocation,
scheduling and encoding.

| Generated kernel | Baseline | Patched |
|---|---:|---:|
| Linear projection, 516×4096×192 | 239.6 ms | 228.5 ms |
| LayerNorm, 129×192 | 14.94 ms | 13.89 ms |
| GELU, 4096 elements | 3.68 ms | 3.52 ms |

[Samples and SASS hashes](compiler-timings.json)

## Testing and environments

On the December 13 Colab A100 checkout at `429edc7` with CUDA 13.0.88, Python
3.13.18 and PyTorch 2.14.1+cu130, the clean repository suite passed 5,521 tests
and skipped 150. The 150 skips covered six Modal-only integration tests, 142
tests requiring generated probe fixtures, one missing FastMM factorization
fixture and one test referencing a local legacy example. The compatibility
fixtures are now available in the repository and the legacy frontend regression
creates the required files in its temporary test directory.

The two CUDA math kernels from the performance branch that failed admission
on `copysign.f32` both compiled and passed six interpreter comparison trials
through the public CLI with CUDA 12.8.61. The preflight and kernel regressions
also ran locally with CPU PyTorch. CUDA hardware tests and emulation exercise
different failure modes.

The baseline December 14 suite ran 5,685 tests. The local Python 3.13 run used
CUDA 12.8.61 tools in Colima and restored the generated SM80 probes and
historical replay fixtures. It passed 5,679 tests and skipped the six tests
that require an explicitly selected GPU backend. Those six tests passed
separately on Modal A100. The distribution wheel built and ran its installed
`status` command.

After the convolution and reduction changes, the same local environment passed
5,691 tests and skipped the six GPU-only integrations. All six passed on
Modal A100 with the final compiler changes. The single local warning is
PyTorch's notice that an even filter with `padding="same"` may require a
padded copy.

CUDA Compute Sanitizer reported **zero errors** on Modal A100 across four
FP32 linear shapes, including `2048×2048×2048`, and twelve ragged gradient
cases. A ragged training fixture also passed 12 checks on `compile --verify`
and 12 on `run --verify-application`. [Hardware results](modal-results.json)
