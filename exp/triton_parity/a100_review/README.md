# A100 benchmark branch review

Both local benchmark branches point to `94003b8ae80c`. The additional scripts and
results are local files in the `openassembler_performance_benchmark` worktree.
The reviewed files include `exp/full_ml_benchmark/repo_audit.md`,
`results/repos/repos_results.json`, `results/repos/processes_results.json`,
`results/ops/summary.json` and the prototypes in `exp/perf_research/`.
The [ten-repository runner and its model fixtures](../../full_ml_benchmark/README.md)
are now available from `main`.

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

| Large inference kernel | Baseline | Fastest tested candidate | Candidate time |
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

The compiler selects smaller convolution tiles for short reductions. For
models captured in eval mode it uses a 1,024-thread block on sufficiently
wide LayerNorm rows when there are at most 64 rows. A separate sweep varied
the batch, channel and image sizes. The selected
convolution policy matched or improved the median on every sampled shape
where it applied, with gains up to 2.22×. The selected LayerNorm geometry
improved the five sampled cases where it applied by 1.26–1.62×.
[Nearby-shape timing samples](nearby-inference-tile-results.json)

Add `--nearby` to run the extra shapes. To compare against the previous
default, run the same script with the compiler at `ddf46e1` on
`PYTHONPATH`.

Changing the block size in training changed the FP32 summation order enough
to fail seven large MobileNet checks in the gradient and momentum state.
Running with only the convolution tile changes passed all 168 checks.
Training capture therefore keeps the existing reduction order. New captures
record the chosen launch geometry in the model plan so older bundles can
still validate against their original kernels.
An older bundle with a 1×1 convolution and BatchNorm/GroupNorm validated
under the updated compiler, including the generated kernel sources, launch
geometry and cubin inventory.

The same release fuses channel scaling and bias addition for GroupNorm and
training-mode BatchNorm. Eval BatchNorm also folds centering into that
elementwise launch. The fused kernels keep separate FP32 arithmetic for each
operation and use the same broadcast semantics across layouts.

The final compiler was rerun with the same MobileNet cases and timing scope.
All correctness checks passed. Inference used 57 launches per step, down
from 65 before tuning and affine fusion.

| MobileNet case | Previous OA | Final OA | Paired Inductor |
|---|---:|---:|---:|
| Small inference | 153 µs | 132 µs | 454 µs |
| Standard inference | 287 µs | 232 µs | 537 µs |
| Large inference | 995 µs | 695 µs | 619 µs |
| Large training | 8.80 ms | 7.89 ms | 3.15 ms |

The latest sanitizer run covered 41 kernel cases, including the explicit
tile choices, the 1,024-thread normalization tail, and both affine kernels.
It reported zero memory errors. [Samples, profiles and correctness gates](model-inference-dispatch-results.json)

## Large inference suite

The ten large inference cases from the performance worktree all passed the
OpenAssembler correctness checks on Modal A100 with CUDA 12.8.1 and
PyTorch 2.7.1+cu128. Each comparison uses nine randomized CUDA-event samples
with resident FP32 inputs and TF32 disabled. All ten paired Inductor medians
were lower. The run used the same kernel choices as the release before those
choices were stored in each newly captured plan.

| Repository | OA (µs) | Inductor (µs) | Inductor / OA |
|---|---:|---:|---:|
| Residual regression | 1,536 | 749 | 0.49× |
| CNN energy | 1,150 | 425 | 0.37× |
| Gated forecaster | 364 | 208 | 0.57× |
| Causal decoder | 2,715 | 1,708 | 0.63× |
| Ragged recommender | 266 | 234 | 0.88× |
| Geometric attention | 230 | 225 | 0.98× |
| Llama mini LM | 4,912 | 2,761 | 0.56× |
| MobileNet depthwise | 694 | 611 | 0.88× |
| ViT encoder | 3,556 | 2,145 | 0.60× |
| Custom kernel hybrid | 494 | 268 | 0.54× |

Two FP32 projection kernels took 1.41 ms in the residual regression trace.
A single dense convolution took 953 µs in the CNN energy trace. Three
FP32 GEMM signatures accounted for 2.47 ms in Llama mini LM.
[Timing samples and kernel profiles](large-inference-sweep-results.json)

## Dense FP32 kernels and model rerun

New plans select a 64×64 output tile for `Linear` when the flattened row
count is at least 384, output width is at least 1,024, and reduction length is
at least 384. Contiguous inputs with a reduction length divisible by 16 can
use four-wide loads. Each kernel checks the input pointers independently and
loads one FP32 value at a time from an unaligned operand. Dense ungrouped
convolution with batches of at least eight, 48–128 output channels, at least
1,024 spatial positions per image, and a 256–1,024 element reduction also
uses the 64×64 tile. Existing plans keep their saved kernel choices.

The isolated measurements use nine samples in randomized order on Modal
A100, with 16 calls per CUDA graph and TF32 disabled. The two OpenAssembler
variants produced bitwise equal outputs and both passed the PyTorch reference
checks. Triton uses the repository's fixed IEEE `32×64` tile in this test.

| Operation | Prior OA (µs) | Tuned OA (µs) | cuBLAS or cuDNN (µs) | Fixed Triton IEEE (µs) |
|---|---:|---:|---:|---:|
| Linear `512×4096×1024` | 516.2 | 318.0 | 270.0 | 1,019.2 |
| Linear `512×1024×4096` | 581.2 | 499.1 | 253.4 | 1,219.5 |
| Linear `1024×1408×512` | 126.2 | 122.8 | 97.3 | 358.5 |
| Linear `2048×8192×512` | 1,270.6 | 1,101.3 | 914.7 | 3,854.1 |
| Linear `1040×1536×384` | 119.7 | 93.6 | 78.3 | 308.7 |
| Linear `1536×2049×1023` | 717.4 | 524.5 | 398.7 | 1,593.8 |
| Linear `129×257×513` | 27.5 | 27.5 | 11.6 | 63.7 |
| Conv2d `16×64×64×64`, 64 outputs | 951.2 | 498.2 | 224.1 | — |
| Conv2d `8×96×48×52`, 128 outputs | 443.3 | 349.4 | 190.8 | — |

Run the kernel comparison on A100 with PyTorch and Triton installed.

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_dense_fp32.py \
  --out /tmp/oa-dense-fp32.json
```

The whole-model rerun used the same configuration as the large inference
sweep. The prior OA column comes from that earlier run. Current OA and
Inductor were timed together in nine randomized samples. All candidates
passed their correctness checks, and the OA trace audit found only native OA
compute kernels. The two training cases each passed all 51 OA checks.

| Large workload | Prior OA (µs) | Current OA (µs) | Current Inductor (µs) |
|---|---:|---:|---:|
| Residual Regression inference | 1,536 | 1,196 | 745 |
| CNN Energy inference | 1,150 | 704 | 424 |
| Causal Decoder inference | 2,715 | 2,446 | 1,705 |
| Llama mini LM inference | 4,912 | 4,421 | 2,544 |
| ViT encoder inference | 3,556 | 3,524 | 2,144 |
| Residual Regression training | — | 4,000 | 2,344 |
| CNN Energy training | — | 4,264 | 1,701 |

For example, run the CNN Energy comparison in a fresh process for each mode.

```bash
for mode in inference training; do
  PYTHONPATH=. python -m exp.full_ml_benchmark.repos.bench_repos \
    --repos cnn_energy --scales large --modes "$mode" \
    --samples 9 --warmups 3 --out-dir "/tmp/oa-cnn-energy-$mode"
done
```

A separate A100 experiment measured a three-product BF16 decomposition with
FP32 accumulation, including both operand packing and output correction.
For `512×4096×1024` it took 213.5 µs versus 386.6 µs for OA FP32 in that run.
For `512×1024×4096`, 374 output elements on random inputs failed the FP32
check (`rtol=1e-4`, `atol=1e-5`). The FP32 route retains ordered FP32 FMA.
[Raw samples, trace results and numerical checks](dense-fp32-results.json)

## Convolution gradients

The compiler records a tile choice in new plans for selected large FP32
input and weight gradients. The input gradient keeps the original ordered
FP32 products. The weight-gradient policy splits the spatial and batch
reduction into shorter chunks and then sums the partial results in a fixed
order. For selected depthwise layers, each thread computes one input-gradient
pixel. For their weight gradients, a block reduces one filter element over
a chunk instead of padding the work to a matrix-multiply tile.

The isolated benchmark compares the old policy, the selected policy, and
cuDNN on the same A100. It checks both native versions against the PyTorch
result and requires exact elementwise agreement for the input gradients. Weight-gradient
timings include the final split reduction. Each number is a median of nine
randomized CUDA-event samples, and each captured graph performs 16 calls
with TF32 disabled.

| Isolated gradient | Prior OA (µs) | Tuned OA (µs) | cuDNN (µs) |
|---|---:|---:|---:|
| CNN Energy dense input | 950.6 | 520.8 | 198.6 |
| CNN Energy dense weights | 874.6 | 421.9 | 517.1 |
| CNN Energy stem input | 695.4 | 263.4 | 60.7 |
| MobileNet pointwise input | 74.4 | 36.6 | 39.4 |
| MobileNet depthwise input | 726.0 | 48.7 | 54.9 |
| MobileNet depthwise weights | 627.3 | 137.6 | 42.5 |
| MobileNet strided stem input | 1,159.6 | 448.4 | 32.4 |

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_conv_gradients.py \
  --out /tmp/oa-conv-gradients.json
```

Standard CNN Energy training took 439 µs versus 1,259 µs in Inductor. The large
training step took 2.79 ms versus 1.70 ms in Inductor and 4.26 ms in the prior
OpenAssembler run. Large CNN Energy inference took 703 µs, close to the 704 µs
result from before the gradient changes.

The paired MobileNet rerun verified all three candidates across three training
steps, including BatchNorm running mean, variance and exact int64 batch counts.
All 195 OpenAssembler checks passed at each scale. The standard step took
2.20 ms versus 2.80 ms in Inductor. The large step took 6.65 ms versus 3.19 ms in
Inductor and 7.89 ms in the prior OpenAssembler run. The current timings include
the newly supported running-state updates.

Large ViT training still fails its numerical gate before timing. In a separate
first-step diagnostic, all checked gradients met the benchmark tolerance, and
six updated weight elements failed it. At those elements the largest gradient
gap was about `6.0e-9`, close to AdamW's `1e-8` epsilon. That gap amplified to
`7.46e-5` in the updated weights. Substituting each backend's gradient into the
first-step AdamW formula reproduced its updated weights within `2.6e-9`.
[Raw samples, correctness checks and ViT diagnostic](conv-gradients-results.json)

## BF16 model matrix operands

`bf16_rne_f32_accum` keeps FP32 model storage and accumulation and rounds both
operands of each matrix product, including the matrix products in backward.
The kernel benchmark compares the full OpenAssembler linear call, cuBLAS with
and without operand conversion, and three Triton tiles that round operands
inside the kernel. All candidates produce FP32 results. Each CUDA graph runs
eight calls, with nine samples in randomized order.

| Linear shape `M×N×K` | OpenAssembler (µs) | cuBLAS with conversion (µs) | cuBLAS prepacked (µs) | Fastest tested Triton tile (µs) |
|---|---:|---:|---:|---:|
| `512×4096×1024` | 97.5 | 63.4 | 42.1 | 94.1 |
| `512×1024×4096` | 177.0 | 76.0 | 47.5 | 156.4 |
| `1024×1408×512` | 43.3 | 22.3 | 16.6 | 37.9 |
| `257×513×129` | 16.4 | 13.2 | 9.1 | 9.5 |

Every arm passed the CPU reference check. cuBLAS with conversion and the
fastest measured Triton candidate led on all four shapes.

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_bf16.py --suite linear \
  --out /tmp/oa-bf16-linear.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_bf16.py --suite models \
  --out /tmp/oa-bf16-models.json
```

The whole-model run compares OpenAssembler's FP32 and BF16 modes to show the
effect of changing operand precision. Each mode uses its own CPU reference.
The report includes timings for experiments that failed the end-to-end check,
with the mismatch counts and errors alongside them. Treat those timings as
diagnostic measurements. The same-input matrix checks recompute the operation
on CPU from the actual intermediate inputs supplied to the device kernel.

| Large inference workload | OA FP32 (µs) | OA BF16 operands (µs) | BF16 mismatched outputs | Max absolute error |
|---|---:|---:|---:|---:|
| Residual Regression | 1,172 | 362 | 72 / 3,584 | 0.000151 |
| Causal Decoder | 2,417 | 764 | 1,409,534 / 16,777,216 | 0.00180 |
| Llama mini LM | 4,742 | 2,264 | 3,416,472 / 4,194,304 | 0.00554 |
| ViT encoder | 3,486 | 1,930 | 133 / 160 | 0.00302 |

All 82 BF16 matrix checks passed at `rtol=3e-4` and `atol=4e-5` when both sides
received the same operands. All four BF16 model outputs failed that tolerance
when the CPU and GPU ran the entire graph independently. In Residual Regression,
small FP32 differences before the second projection changed which BF16 value
522 activation elements rounded to in the diagnostic run. The later projection
matched when supplied the same activations.

An isolated packing experiment compared integer rounding with SM80's two-value
BF16 conversion instruction. All six shape and layout cases produced equal
packed bits. The `4096×1024` contiguous case fell from 20.1 µs to 18.8 µs, while
its transposed variant took about 60 µs with either method. The result points
to transposed memory access as the larger packing cost for that shape.
[Timing samples, precision checks and per-operation diagnostics](bf16-results.json)

### BF16 packing and matrix tiling

An A100 follow-up compared newly compiled kernels with the initial BF16
implementation. A block loads a 32×32 tile from adjacent FP32 addresses,
rounds each value and writes it to shared memory. The threads then read
the tile in transposed order and write adjacent BF16 pairs. Both paths
write zero padding and produce identical bits across the eleven measured
shapes. A captured plan uses the tiled path for a transposed operand
when both matrix dimensions reach 32 and all batches together contain at
least 131,072 elements.

| Transposed FP32 input `batch×rows×cols` | Original pack (µs) | Tiled pack (µs) |
|---|---:|---:|
| `1×512×4096` | 32.90 | 8.83 |
| `1×4096×1024` | 59.39 | 17.66 |
| `1×1024×1408` | 24.83 | 6.91 |
| `64×128×64` | 8.19 | 4.61 |
| `35×67×71` | 6.14 | 5.63 |
| `1×67×71` | 2.82 | 3.33 |

For `512×1024×4096`, a GEMM with direct pointer updates and address reuse
reduced matrix-only time from 120.45 to 57.22 µs and passed the full-linear
timing and correctness checks. The same candidate cut the bare
`1024×1408×512` product from 22.78 to 19.71 µs. Its full linear call
increased from 43.01 to 47.36 µs, so that shape keeps its original schedule. Both
candidates matched the original kernels bit for bit on the isolated inputs.
The isolated comparisons used nine randomized samples of eight launches
from a CUDA graph. Newly captured BF16 bundles record their kernel policy
and existing bundles can still be loaded.

| Linear shape `M×N×K` | Original OA (µs) | Tuned OA (µs) | cuBLAS with conversion (µs) | Fastest tested Triton tile (µs) |
|---|---:|---:|---:|---:|
| `512×4096×1024` | 96.26 | 97.41 | 64.64 | 93.95 |
| `512×1024×4096` | 177.02 | 126.72 | 77.44 | 156.42 |
| `1024×1408×512` | 43.26 | 42.24 | 22.27 | 37.76 |
| `257×513×129` | 16.26 | 16.38 | 13.18 | 9.47 |

All linear candidates passed the same CPU reference check. OpenAssembler led
the tested Triton tiles on the long-K shape. cuBLAS led on all four shapes.

| Large inference workload | Original BF16 (µs) | Tuned BF16 (µs) | BF16 output mismatches vs. independent CPU |
|---|---:|---:|---:|
| Residual Regression | 363.78 | 313.34 | 72 / 3,584 |
| Causal Decoder | 761.60 | 758.40 | 1,409,534 / 16,777,216 |
| Llama mini LM | 2,030.72 | 2,021.38 | 3,416,472 / 4,194,304 |
| ViT encoder | 1,927.55 | 1,929.98 | 133 / 160 |

Both BF16 policies produced bit-identical outputs on all four models. All 82
matrix operations passed when checked on the same inputs. The unchanged
end-to-end CPU differences make these model timings diagnostic.

Large Residual Regression training took 1.07 ms per step with the tuned
BF16 kernels and 1.30 ms with the original kernels. The step includes
forward, loss, backward and an SGD update. The first-step prediction, loss,
gradients and updated weights matched bit for bit across both GPU variants.
Against the independent CPU reference, the loss, gradients and updated
weights passed the tolerance. The prediction had 72 of 3,584 elements
outside tolerance in both variants.
[Paired timing samples, reference checks and sanitizer cases](bf16-tiling-results.json)

```bash
for suite in linear models training; do
  PYTHONPATH=. python exp/triton_parity/a100_review/bench_bf16.py \
    --suite "$suite" --compare-legacy --out "/tmp/oa-bf16-$suite-paired.json"
done
```

## Checked gather and its dense gradient

PyTorch `gather` now lowers to one OpenAssembler launch. For each result,
the kernel checks the full int64 index on the device before loading the
source value. The dense FP32 derivative adds contributions in index order.
For sufficiently large final-axis gathers with matching outer shapes, a
block stages one fiber in shared memory, accumulates its gradient, and
writes the row. Other shapes use a parallel search over the index tensor.

The A100 run compared preallocated outputs under eight calls per CUDA graph
and nine randomized samples per shape. The derivative includes writing the
entire dense input gradient, including zero-valued entries. PyTorch used
eager `gather` or zeroing followed by `scatter_add_`. Inductor compiled those
same calls with fixed shapes. All outputs matched the independent CPU
reference exactly for the binary-fraction inputs. The table shows a subset of
the benchmark shapes and the schedule selected by the model frontend.

| Source → index shape and dimension | OA forward (µs) | Inductor forward (µs) | OA backward (µs) | PyTorch backward (µs) | Inductor backward (µs) |
|---|---:|---:|---:|---:|---:|
| `[512, 2048] → [512, 16]`, last | 3.20 | 3.33 | 8.70 | 11.39 | 11.78 |
| `[512, 4096] → [512, 128]`, last | 4.22 | 4.22 | 26.75 | 13.95 | 19.07 |
| `[512, 1024] → [512, 512]`, last | 5.63 | 4.74 | 73.34 | 14.46 | 17.28 |
| `[64, 197, 64] → [64, 37, 64]`, middle | 5.38 | 5.50 | 93.44 | 12.67 | 14.98 |

Shared accumulation reduced the first case's derivative from 57.22 to
8.70 µs. That schedule also improved all of the measured final-axis shapes
inside its dispatch rule. The table records the initial middle-axis kernel.
[Timings, boundary sweep and memory checks](gather-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_gather.py --inductor \
  --out /tmp/oa-gather.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_gather.py --boundary-sweep \
  --out /tmp/oa-gather-boundaries.json
```

### Middle-axis gather gradients

For a middle-axis gather, neighboring columns in the source are contiguous
in memory. One block stages eight neighboring columns and keeps their
gradient sums in shared memory. Each lane owns one column and visits index
entries in order. The selected kernel loads four indices and seeds before
updating the sums. It keeps the addition order for repeated indices.
Partial tiles mask loads and stores for coordinates outside the tensor.

The compiler selects this schedule for matching non-gather dimensions when
the trailing extent provides at least eight adjacent coordinates, the launch
has at least 32 blocks, the selected extent times the source extent reaches
128, and the shared tile fits in 32 KiB. The paired comparison uses the same
preallocated output and CUDA graph replay method as above.

| Source → index shape and axis | General OA (µs) | Eight columns (µs) | Eight columns with grouped reads (µs) | PyTorch (µs) | Inductor (µs) |
|---|---:|---:|---:|---:|---:|
| `[64, 197, 64] → [64, 37, 64]`, 1 | 93.95 | 12.03 | 10.50 | 12.67 | 14.21 |
| `[64, 197, 64] → [64, 131, 64]`, 1 | 310.66 | 27.52 | 22.02 | 19.33 | 22.53 |
| `[33, 131, 67] → [33, 17, 67]`, 1 | 21.38 | 7.94 | 7.17 | 10.11 | 9.60 |
| `[171, 1536] → [29, 1536]`, 0 | 32.90 | 9.22 | 7.94 | 9.98 | 8.58 |
| `[16, 31, 33, 7] → [16, 8, 33, 7]`, 1 | 8.19 | 4.74 | 4.35 | 9.86 | 7.94 |
| `[13, 33, 35] → [13, 17, 35]`, 1 | 9.73 | 6.02 | 5.25 | 9.22 | 6.78 |

All benchmark candidates matched the CPU reference exactly on the test
inputs. PyTorch led the dense selection, where the OpenAssembler and
Inductor medians were within 0.52 µs. The smallest tested shape,
`[1, 13, 3] → [1, 41, 3]`, keeps the general schedule and trails both
baselines. [Raw timings and verification](gather-column-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_gather.py --column-sweep --inductor \
  --out /tmp/oa-gather-columns.json
```

## Compact index selection

`index_select` and `x[..., positions, :]` read a one-dimensional int64 index
directly. The backward kernel uses one thread per FP32 destination and adds
matching seeds in selection order. For a reused vector of at least 16 picks,
the compiler builds a bitmap once and reuses it across other axes. When the
bitmap needs two to 32 words per destination, the build kernel also records
which words contain matches so the gradient can skip the others. The bitmap
policy requires at least 32 fibers per selected position and at most 8 MiB of
temporary storage.

The A100-SXM4-40GB results use nine randomized rounds of eight replayed calls.
The timings include the mask build and gradient. Backward rows used
`index_add_` with a zeroed destination for the PyTorch and Inductor controls.
All paths matched the CPU result exactly for the tested binary fractions and
repeated positions.

| Input shape | Axis | Picks | OpenAssembler forward | Inductor forward | OpenAssembler direct scan backward | OpenAssembler bitmap backward | Inductor backward |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512×2048 | 1 | 16 | 3.20 µs | 3.07 µs | 55.55 µs | 17.41 µs | 11.52 µs |
| 512×4096 | 1 | 128 | 4.10 µs | 4.10 µs | 710.91 µs | 38.02 µs | 18.56 µs |
| 64×197×64 | 1 | 131 | 7.04 µs | 4.61 µs | 285.18 µs | 15.10 µs | 12.93 µs |
| 171×1536 | 0 | 29 | 3.33 µs | 3.07 µs | 25.73 µs | 7.17 µs | 7.55 µs |
| 512×768 | 0 | 384 | 5.25 µs | 3.84 µs | 413.82 µs | 14.72 µs | 9.86 µs |
| 3×257×127 | 1 | 73 | 3.20 µs | 3.07 µs | 27.14 µs | 7.04 µs | 7.17 µs |

All 18 zero-TOML repository cases passed on A100, including training with
negative and repeated positions, replay using automatically discovered signed
input ranges, and a same-address replay after an invalid index. Compute
Sanitizer found zero memory errors across 111 kernel cases. Racecheck and
Synccheck also passed the index-selection cases.

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_gather.py \
  --index-select --inductor --out /tmp/oa-index-select.json
```

[Raw timings and exact comparison results](index-select-results.json)

## Selected FP32 projection

Many scoring models use a linear layer followed by a last-axis gather of a
shortlist. When the gather is the sole consumer of the dense scores, the
compiler can replace both forward steps with one kernel. The kernel stages
selected weight rows in shared memory and accumulates each dot product in
the same FP32 FMA order as the general projection. It checks indices before
loading a weight row and applies the normal bias. The full forward logits
tensor is removed from the compiled plan.

The model compiler admits measured FP32 shapes with an input width from 128
through 1,024 in multiples of 32, an output width of at least 512, and at
most 64 selected values per row. The full output width must be at least 16
times the shortlist width. Small batches can stage complete weight rows.
Larger batches use 32-element depth tiles with the number of selected rows
per block chosen from the shortlist and shape.

The paired benchmark measures the two-operator inference boundary. It uses
preallocated result buffers, nine randomized samples of eight calls in a
CUDA graph, and disables TF32 in the PyTorch and Inductor controls. The
report records CPU reference errors and bitwise agreement between the two
OpenAssembler paths.

| Rows × output width × input width | Picks per row | OA dense and gather (µs) | Selected OA (µs) | PyTorch (µs) | Inductor (µs) |
|---|---:|---:|---:|---:|---:|
| `512×8192×512` | 16 | 391.55 | 30.59 | 336.13 | 326.14 |
| `512×4096×1024` | 32 | 408.83 | 81.15 | 360.45 | 351.49 |
| `256×16384×256` | 8 | 281.34 | 12.67 | 178.43 | 169.73 |
| `128×2048×256` | 63 | 35.84 | 17.54 | 32.90 | 26.75 |
| `1×32768×1024` | 4 | 1,063.30 | 33.02 | 103.68 | 103.55 |
| `1×4096×256` | 16 | 26.50 | 8.32 | 6.78 | 6.53 |

The 512-row, 8,192-output case removes a 16 MiB FP32 forward tensor and
produces a 32 KiB shortlist. All selected candidates reproduced the unfused
OpenAssembler bits across all 14 measured shapes. The batch-one 256-feature
case still trails both baselines. At `512×1024×4096` with 64 picks, the dense
OpenAssembler projection and gather took 505.34 µs and the fastest selected
candidate took 606.08 µs. That input depth is outside the dispatch rule.
[Paired timings, boundary results and test evidence](selected-linear-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_selected_linear.py --inductor \
  --out /tmp/oa-selected-linear.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_selected_linear.py --inductor \
  --boundary-sweep --out /tmp/oa-selected-linear-boundary.json
```

## Shared linear shortlists

`Linear` followed by a last-axis `index_select` or integer-vector bracket
indexing can reuse one shortlist across all activation rows. The compiler
removes the full FP32 projection if the selected result is its only use.
The fused route reads the vector directly and preserves the sequence of
FP32 fused multiply-add operations. When shared memory holds the complete
dot product, the fused kernel loads four operands at a
time. The packed route selects the corresponding weight and optional bias
rows once and runs a smaller FP32 matrix product. It covers cases such as
770 input features that fall outside the fused route's 32-element depth
tiles. Both preserve duplicate outputs and check the full int64 range.

For larger packed cases, the dispatch covers between 32 and 512 activation
rows, 128 to 4,096 input features, and 32 to 512 picks, with a full output
width at least eight times the selected width. It preserves whether the
original matrix kernel needs zero padding at the end of the reduction.
Small aligned selections use the fused shape rules. The original dense
projection stays live if the model exposes its complete output.

Training keeps the public gradient shapes. The backward pass builds a bitmap
of pick positions for each class and accumulates repeated positions in input
order. On eligible shapes with up to 512 picks, the input, weight, and bias
derivatives all read the compact gradient. For example, a batch of 512 rows
with 8,192 output classes and 16 picks replaces a 16 MiB upstream gradient
with 32 KiB of gradient values and 64 KiB of class bitmaps.

The input derivative visits unique classes in ascending order. The scalar
schedule stages larger vectors in shared memory. The packed schedule instead
orders both operands by class and lets the tiled FP32 matrix kernel reuse
values across activation rows and input features. It packs one contribution
per class. Duplicate and padding slots contribute negative zero, which
preserves the accumulator's sign when it is already zero. A final check
replays the original reduction for possible negative zeros or when the weights
contain NaN or infinity. Weight and bias
derivatives expand back to full parameter shape by copying the first result
for each selected class. A feature scan preserves NaN propagation when omitted
weight-gradient rows would multiply a zero gradient by a nonfinite value.

On A100-SXM4-40GB, the inference results below include all launches in each
route. The raw samples contain nine randomized rounds of eight CUDA graph
calls. All OpenAssembler variants matched the dense OpenAssembler output bit
for bit. The Inductor packed control explicitly selects weight and bias rows
before multiplication. The direct Triton control uses FP32 IEEE arithmetic
and the faster of its two tested tile shapes.

| Rows × output width × input width | Picks | Dense OA (µs) | Shared OA (µs) | Inductor (µs) | Packed Inductor (µs) | Direct Triton (µs) |
|---|---:|---:|---:|---:|---:|---:|
| 1×32768×1024 | 4 | 1,063.17 | 26.62 | 103.30 | 11.65 | 40.45 |
| 1×4096×256 | 16 | 26.62 | 7.04 | 6.40 | 7.81 | 9.60 |
| 32×8192×128 | 4 | 27.78 | 6.27 | 18.18 | 13.95 | 7.81 |
| 128×8193×256 | 13 | 74.62 | 10.11 | 67.58 | 18.56 | 12.93 |
| 256×16384×256 | 8 | 282.37 | 9.86 | 169.47 | 15.74 | 12.29 |
| 512×8192×512 | 16 | 392.70 | 30.34 | 326.27 | 18.43 | 22.27 |
| 512×4096×1024 | 32 | 408.32 | 73.34 | 350.85 | 112.00 | 69.25 |
| 128×4096×770 | 128 | 148.22 | 63.23 | 99.33 | 20.61 | 60.29 |
| 512×4096×512 | 512 | 206.46 | 73.86 | 178.94 | 44.67 | 110.98 |
| 512×1024×4096 | 64 | 660.61 | 274.94 | 433.66 | 129.41 | 277.50 |

The original 11-shape sweep checked the derivatives bit for bit against the
dense OpenAssembler kernels. Its full SGD measurements used the earlier
optimizer, which still materialized the full upstream gradient.
[Raw inference and earlier gradient measurements](shared-shortlist-results.json)

### Paired training with compact gradients

The full SGD timings below include the forward pass, mean squared error,
backward pass and parameter updates. Each candidate replays eight steps per
sample, with nine samples taken in randomized order on the same
A100-SXM4-40GB. The previous OpenAssembler optimizer is from `ac75c40`.
Both OpenAssembler plans use the same compiler and runtime. The two plans
matched bit for bit on first-step loss, predictions, gradients and final
parameters. Eager PyTorch and both Inductor controls passed the first-step
and final-parameter comparisons within FP32 tolerance.

| Rows × output width × input width | Picks | Previous OA (µs) | Compact OA (µs) | Inductor (µs) | Packed Inductor (µs) |
|---|---:|---:|---:|---:|---:|
| 512×8192×512 | 16 | 328.19 | 254.46 | 1,041.79 | 90.37 |
| 128×8193×256 | 13 | 111.62 | 93.98 | 157.02 | 49.16 |
| 32×8192×128 | 4 | 76.61 | 76.15 | 64.02 | 43.86 |
| 512×4096×512 | 32 | 346.93 | 236.47 | 585.29 | 78.81 |
| 128×4096×770 | 128 | 589.49 | 279.94 | 301.36 | 87.32 |
| 512×4096×512 | 512 | 1,297.76 | 937.24 | 590.01 | 155.47 |

The smaller four-pick workload uses the previous backward path because the
compact setup consumed more time than it saved. OpenAssembler beats Inductor
on the original graph in four cases. Packed Inductor is faster in all six.
That 512-pick kernel profile attributes 393.25 µs to the input derivative and
117.00 µs to MSE, making them the largest measured costs in that case.
[Raw paired training timings and operator profile](shared-shortlist-backward-results.json)

All 21 zero-TOML repository cases passed on A100. The fused and packed examples
include signed and duplicate positions. The packed training case uses 770
features and 129 picks. Compute Sanitizer passed 137 kernel cases, including
multiword bitmaps, out-of-range int64 IDs, nonfinite weight and feature tails,
and a signed-zero underflow. Racecheck and Synccheck also passed the shared
shortlist kernels.

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_selected_linear.py \
  --shared-index --inductor --triton --out /tmp/oa-shared-shortlist.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_shortlist_backward.py \
  --shared-index --sgd --inductor --profile-stages --out /tmp/oa-shared-shortlist-sgd.json
```

### Packed FP32 matrix schedules for inference and training

Eligible packed projections can use a 16×32 output tile or a 32×32 output
tile with a 32-element reduction tile. The compiler selects a tile that
preserves the original projection's treatment of the reduction tail. The
timing includes selecting weight and bias rows and computing the projection.
Every native candidate matched the full OpenAssembler projection bit for
bit, including the 770-feature tail.

| Rows × output width × input width | Picks | Default packed OA (µs) | Tiled packed OA (µs) | Packed Inductor (µs) | Direct Triton (µs) |
|---|---:|---:|---:|---:|---:|
| 512×4096×1024 | 32 | 75.01 | 61.82 | 116.86 | 71.68 |
| 128×4096×770 | 128 | 63.23 | 57.47 | 20.10 | 59.90 |
| 512×4096×512 | 512 | 73.73 | 56.06 | 44.03 | 110.59 |
| 512×1024×4096 | 64 | 222.08 | 178.18 | 103.81 | 216.58 |
| 384×4096×512 | 512 | 52.48 | 49.02 | 35.46 | 77.44 |
| 512×4096×256 | 384 | 30.85 | 29.06 | 27.14 | 40.32 |

The original tiles led four of five separate tests on large dense
projections. The packed schedule applies to operators whose captured
projection feeds an eligible shortlist.

The paired training benchmark keeps the forward and MSE schedules identical
between candidates. It compares the scalar shortlist input derivative with
the sorted packed matrix product and its final check. The comparison covers
the first loss, prediction and gradients, and the final parameters after
repeated SGD steps. All OpenAssembler pairs matched bit for bit.

| Rows × output width × input width | Picks | Scalar input derivative SGD (µs) | Packed input derivative SGD (µs) | Inductor SGD (µs) | Packed Inductor SGD (µs) |
|---|---:|---:|---:|---:|---:|
| 512×4096×512 | 32 | 225.50 | 211.18 | 585.52 | 71.60 |
| 128×4096×770 | 128 | 264.60 | 219.60 | 298.62 | 83.75 |
| 512×4096×512 | 512 | 785.14 | 365.69 | 591.66 | 153.77 |
| 32×4096×128 | 512 | 275.66 | 151.51 | 72.05 | 56.01 |

On the 512-row, 512-pick case, packing both derivative operands, multiplying,
and checking the result took 71.21 µs in the operator trace. Packed Inductor
still led all four training cases. All 21 repository cases passed. Compute
Sanitizer found zero memory errors across 158 kernel cases, and Racecheck
and Synccheck passed the packed schedules. Coverage includes invalid IDs,
duplicate picks, signed zeros, nonfinite weights and shifted operands.
[Raw timing samples, correctness checks and operator profiles](tiled-shortlist-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_selected_linear.py \
  --shared-index --inductor --triton --out /tmp/oa-tiled-shortlist-inference.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_shortlist_backward.py \
  --shared-index --sgd --inductor --compare-scalar-shortlist-dx --profile-stages \
  --out /tmp/oa-packed-shortlist-training.json
```

### Fused shortlist expansion and SGD

When a shared shortlist gradient is a terminal weight or bias gradient, a
native step with plain SGD can write the dense gradient and apply the update
in one kernel. The kernel performs the original FP32 multiply and subtract.
It skips a parameter store when the resulting bits are identical, so a
typical unselected row with a zero gradient needs no parameter write. The
same arithmetic handles nonfinite gradients and both signs of zero.

The saved plan records which gradients qualify. Their operands remain live
through the update even with workspace reuse. The public `backward` and
`update` calls use the expanded gradient directly, so edits made between
those calls take effect. Separate updates also apply to optimizers with
momentum, weight decay or Adam state, and to steps with gradient clipping.

On an A100-SXM4-40GB, the weight-gradient expansion and update for a
`4096×512` parameter and 512 picks took 20.48 µs in one kernel. The two
original launches took 36.86 µs. Both paths produced bitwise-equal dense
gradients and weights in that kernel comparison.

| Rows × output width × input width | Picks | Separate OA SGD (µs) | Fused OA SGD (µs) | Inductor (µs) | Packed Inductor (µs) |
|---|---:|---:|---:|---:|---:|
| 512×8192×512 | 16 | 228.99 | 204.67 | 1,009.15 | 77.95 |
| 128×8193×256 | 13 | 114.50 | 93.12 | 191.46 | 57.63 |
| 512×4096×512 | 32 | 209.81 | 187.50 | 566.60 | 77.41 |
| 128×4096×770 | 128 | 212.11 | 187.54 | 286.34 | 78.08 |
| 512×4096×512 | 512 | 348.91 | 339.49 | 567.38 | 147.82 |
| 32×4096×128 | 512 | 146.02 | 135.04 | 69.07 | 53.55 |

The paired SGD runs enabled buffer reuse and matched first-step loss,
predictions, gradients and final weights bit for bit. All 21 repository cases
passed. The packed repository case also edited an unselected gradient row
before a separate `update` call and checked the resulting parameter change.
The GPU sanitizer suite covered 162 cases, including both learning-rate zero
signs, duplicate picks and nonfinite inputs in the fused kernel.
[Raw kernel and training measurements](fused-shortlist-sgd-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_shortlist_backward.py \
  --shared-index --sgd --inductor --reuse-storage --profile-stages \
  --compare-separate-shortlist-sgd --out /tmp/oa-fused-shortlist-sgd.json
```

## Tiled mean squared error

Native FP32 training outputs with at least 16,384 elements use two MSE
launches. The first computes one sum per contiguous 1,024-element tile. It
uses vector loads for aligned full tiles and guarded scalar loads for shifted
storage or a partial tile. The second sums those values and applies `1/N`.
The reduction order is fixed for each shape. The tiled loss had a maximum
relative error of `1.2e-7` against a double-precision reference rounded to
FP32. The paired training runs matched first-step gradients and final weights
bit for bit.

These median A100-SXM4-40GB times include every launch needed to return the
scalar loss. Each candidate ran nine samples in randomized order. Direct
Triton is the faster of two separately measured tiled reductions with 1,024
or 2,048 input elements per tile and multiply-add fusion disabled.

| Elements | Single-block OA (µs) | Tiled OA (µs) | Inductor (µs) | Direct Triton (µs) |
|---:|---:|---:|---:|---:|
| 4,096 | 4.22 | — | 6.53 | 4.74 |
| 16,384 | 7.42 | 6.66 | 8.45 | 4.86 |
| 65,536 | 19.46 | 7.04 | 16.13 | 5.12 |
| 65,793 | 19.58 | 7.55 | 17.02 | 5.38 |
| 65,793, shifted pointers | 19.58 | 8.19 | 17.15 | 5.25 |
| 262,144 | 67.84 | 7.55 | 16.00 | 5.89 |
| 1,048,576 | 281.34 | 9.47 | 20.74 | 7.81 |
| 4,194,304 | 2,141.57 | 29.44 | 57.60 | 23.42 |

On the `512×4096×512` shared projection with 512 picks, the full SGD step
dropped from 894.86 to 766.96 µs in a separate paired run. Inductor took
565.12 µs on the original graph and 147.61 µs with explicitly packed weights.
The input-gradient kernel remains the largest cost in the OpenAssembler step
at 393.71 µs. All 21 repository cases and 145 kernel memory checks passed.
Racecheck and Synccheck covered the MSE partial-sum and finalization kernels
with aligned and shifted pointers, odd tails, and nonfinite inputs.
[Raw MSE and SGD timings and correctness checks](tiled-mse-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_mse.py \
  --triton --out /tmp/oa-tiled-mse.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_shortlist_backward.py \
  --shared-index --sgd --inductor --compare-single-block-mse --profile-stages \
  --out /tmp/oa-tiled-mse-sgd.json
```

## Shortlist training on A100

The wide last-axis gather derivative retains the dense output buffer. Each
block zeros one row, stages the selected gradient values and indices, and
writes each selected destination once after summing duplicate contributions
in pick order. It checks the full int64 index before using it. The schedule
uses vector stores to zero rows whose length is a multiple of four and
scalar stores for other widths.

For eligible selected projections, the input-gradient kernel sorts each row's
class IDs in shared memory and uses the existing gather gradient values.
The FMA sequence follows the original ascending class order. The weight
gradient uses one 32-bit occupancy mask per class and group of 32 input rows.
It follows the original ascending row order and returns the full matrix.
Separate on-device scans check current weights and features on each backward
pass. Nonfinite operands and a possible change in the sign of zero trigger
the dense reduction. These stages run on the same CUDA stream.

The forward-and-backward run on A100 80 GB PCIe uses a supplied gradient and
one duplicate class per row. The PyTorch and Inductor controls differentiate
the original `Linear` followed by `gather` with `torch.func.vjp`. All 11 shapes
passed the numerical comparison, and the OpenAssembler outputs and gradients
matched the previous OpenAssembler bits. The `512×8192×512` case took
279.30 µs, down from 1,716.22 µs, with Inductor at 807.04 µs. Isolated gather
backward went from 168.45 to 20.35 µs. Including preprocessing, the input
gradient went from 1,106.56 to 45.06 µs and the weight gradient from 421.76
to 108.54 µs. The compiled forward and backward beat Inductor in eight of 11
cases. The paths for widths 4,095 and 2,048 kept the standard dense
derivatives under the current policy and trailed Inductor.

The separate A100 SXM4 40 GB run captures the PyTorch model, builds an
OpenAssembler bundle, and times `Runtime.train_step` with MSE and plain SGD.
The controls compute the same loss, predictions, input and parameter
gradients, and in-place updates. The checks compare the first step and the
final weights after replay. Both runs use static shapes, FP32 with TF32
disabled, and nine paired CUDA-event samples with eight calls per CUDA graph.

| Rows × classes × features | Picks | OpenAssembler (µs) | PyTorch (µs) | Inductor (µs) |
|---|---:|---:|---:|---:|
| `512×8192×512` | 16 | 326.40 | 907.65 | 860.42 |
| `128×8193×256` | 13 | 110.21 | 189.70 | 156.54 |
| `256×16384×256` | 8 | 213.50 | 541.70 | 487.94 |
| `128×32768×128` | 32 | 252.42 | 318.98 | 275.20 |
| `32×8192×128` | 4 | 75.52 | 83.20 | 61.95 |
| `256×7999×256` | 32 | 143.23 | 285.82 | 270.85 |
| `512×4096×512` | 32 | 239.10 | 491.01 | 467.46 |

The published compiler passed 5,744 local tests with 15 hardware-only skips.
All 15 repository cases passed separately on Modal A100. The zero-TOML
shortlist training case checks the actual input and parameter gradients and
optimizer weights over three representative batches. Compute Sanitizer
reported zero memory errors across 95 cases. Racecheck and Synccheck also
passed the new gradient cases, including duplicate indices, partial tiles,
and dense fallback for NaN and infinity.
[Raw timings, dispatch choices, numerical checks and sanitizer evidence](shortlist-training-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_shortlist_backward.py --inductor \
  --out /tmp/oa-shortlist-backward.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_shortlist_backward.py --inductor \
  --sgd --out /tmp/oa-shortlist-sgd.json
```

## Compact FP32 attention

The FP32 score product applies the scaling factor in its epilogue and reads
keys in their original layout. In causal mode it skips blocks entirely in
the future. The softmax still writes a dense probability matrix. The grouped
score and value products read the corresponding compact key/value head
directly. Copies needed by the derivative graph run when backward runs.

The benchmark captures the full selected attention operation and three large
models. It compares the previous graph, the compact graph and Inductor in
paired CUDA-event samples from CUDA graph replay with FP32 and TF32 disabled.
The native variants check full outputs against PyTorch and record bitwise
agreement against the previous OpenAssembler graph. Reported latencies
exclude compilation and device transfers.

The compact path matched the previous OpenAssembler output bits on all six
attention shapes and all three full models. It reduced grouped attention
from seven launches to three and beat Inductor on all four grouped shapes.
The two equal-head cases still trail Inductor. The Triton control uses a
fused IEEE FP32 kernel with online softmax and direct grouped-head loads.
The table shows the lowest median of its three tested tiles. Triton was
faster on five of the six shapes. The standalone comparisons and the
full-model runs each used an A100 SXM4 40 GB.

| Batch × query heads × KV heads | Query × key length | Head width | Previous OA (µs) | Compact OA (µs) | Inductor (µs) | Triton (µs) |
|---|---|---:|---:|---:|---:|---:|
| `8×8×4` | `128×128` | 64 | 102.53 | 61.95 | 80.13 | 51.71 |
| `8×8×8` | `256×256` | 64 | 377.73 | 163.33 | 84.74 | 159.87 |
| `2×8×2` | `512×512` | 64 | 302.98 | 182.02 | 223.87 | 178.18 |
| `3×4×2` | `65×97` | 40 | 31.49 | 28.54 | 58.75 | 19.84 |
| `4×8×2` | `64×64` | 32 | 27.26 | 17.15 | 31.87 | 9.86 |
| `16×6×6` | `197×197` | 64 | 392.06 | 211.71 | 123.26 | 279.55 |

| Large model | Previous OA (µs) | Compact OA (µs) | Inductor (µs) | Native forward launches |
|---|---:|---:|---:|---:|
| Llama Mini LM | 4,368.77 | 4,249.98 | 2,432.90 | 246 → 230 |
| Causal Decoder | 1,890.69 | 1,721.60 | 1,291.39 | 24 → 22 |
| ViT Encoder | 3,470.72 | 3,406.21 | 1,939.71 | 177 → 165 |

The separate ten-repository large inference runner passed every
OpenAssembler correctness gate. CNN Energy and Geometric Attention were
faster than Inductor in this run. Llama Mini LM had the largest absolute gap
at 4.31 ms versus 2.56 ms. The evidence file records the timings, compile
times and correctness results for each workload.

The full local suite passed 5,747 tests with 16 hardware-only skips. All 16
zero-TOML A100 repository cases passed. The added case trains and
replays a model with both causal GQA and an additive FP32 mask, including a
fully masked query row. Verification checks the mask gradient as well as
the query, key, value and trainable projection. Compute Sanitizer reported
zero memory errors across 98 kernel cases. Racecheck and Synccheck passed
the compact attention cases with partial tiles and three query
heads per key/value head.
[Paired samples, tile sweep and hardware checks](compact-attention-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_attention.py --inductor --triton \
  --out /tmp/oa-attention.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_attention.py --inductor \
  --models --out /tmp/oa-attention-models.json
```

## Compensated TF32 projections

This mode splits each FP32 operand into a TF32 leading term and a residual.
The product accumulates the leading term and two cross terms in separate
FP32 accumulators, then adds them. The compiler selects the path for
eligible forward `Linear` shapes. It keeps FP32 gradient kernels and verifies
the model against the original PyTorch computation. The A100 test also
compares isolated projections with Triton TF32x3 and Inductor with TF32 disabled.

The first native kernel produced timing-dependent errors on long chains of
TF32 instructions. The same PTX passed with ptxas. Raising the issue gap to
15 cycles and disabling reuse hints did not eliminate the errors. Draining
between TF32 instructions yielded exact results in four repeated tests with
binary fractions at `64×64×128` and `512×1024×4096`. With random FP32 values,
the compensated `512×1024×4096` projection still had 1,328 of 524,288 outputs
outside `rtol=1e-4, atol=1e-5`. The compiler uses the tuned FP32 projection
for that reduction length. It also keeps aligned projections that expand the
output width and include bias on their tuned FP32 kernels.

The benchmark measures CUDA graph replay with nine randomized rounds of eight
calls. The isolated projections use identical input, weight and output
addresses for the OpenAssembler and direct Triton timings. The OpenAssembler
timings include packing and output processing. The benchmark checks both
OpenAssembler modes for correctness even when they select the same FP32
kernels, and reports one timing for that case. Full-model tolerances come
from the corresponding large workload in the repository benchmark.

| Linear projection (M×N×K) | OpenAssembler FP32 | OpenAssembler TF32x3 | Inductor FP32 | Fastest tested Triton TF32x3 |
|---|---:|---:|---:|---:|
| 512×4096×1024 with bias | 409.47 µs | – | 353.28 µs | 257.02 µs |
| 1024×1408×512 with bias | 161.66 µs | – | 144.77 µs | 92.29 µs |
| 1024×512×1408 with bias | 249.47 µs | 221.18 µs | 162.82 µs | 107.39 µs |
| 2048×8192×512 with bias | 1,420.93 µs | – | 1,186.69 µs | 923.01 µs |
| 2048×8192×512 without bias | 1,117.82 µs | 1,359.62 µs | 1,179.78 µs | 919.04 µs |
| 513×1025×513 with bias | 103.42 µs | 96.90 µs | 73.34 µs | 79.49 µs |
| 512×1024×4096 with bias | 660.22 µs | – | 437.50 µs | 302.46 µs |

| Large model inference | OpenAssembler FP32 | OpenAssembler TF32x3 | Inductor FP32 | TF32x3 projection recipes |
|---|---:|---:|---:|---:|
| Residual Regression | 1,165.82 µs | – | 702.34 µs | 0 |
| Causal Decoder | 1,724.54 µs | 1,663.23 µs | 1,291.90 µs | 3 |
| Llama Mini LM | 4,242.94 µs | 4,105.86 µs | 2,418.56 µs | 4 |
| ViT Encoder | 3,408.38 µs | – | 1,938.30 µs | 0 |

Every candidate passed the output checks against PyTorch FP32. The mode
reduced large Causal Decoder latency by 3.6% and Llama Mini LM by 3.2%.
It increased latency by 21.6% for the widest isolated projection in this run.
The two largest absolute prediction differences with TF32x3 enabled were
`1.00e-5` for Causal Decoder and `8.58e-6` for Llama Mini LM. The zero-TOML
training case also verifies FP32 parameter gradients over two supplied
batches. [Raw A100 timings, tolerances and verification](tf32-projection-results.json)

```bash
PYTHONPATH=. python exp/triton_parity/a100_review/bench_tf32_projections.py \
  --operators --inductor --triton --out /tmp/oa-tf32-operators.json
PYTHONPATH=. python exp/triton_parity/a100_review/bench_tf32_projections.py \
  --inductor --out /tmp/oa-tf32-models.json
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

The subsequent tuning, fusion and representative batch changes passed 5,701
local tests. All eight GPU-only repository integrations passed on A100. The
public `cnr --backend modal --verify` command also passed 21 checks in both
compilation and replay with two supplied training batches.

The dense FP32 and transposed convolution changes passed 5,706 local tests.
All nine GPU-only integrations passed on A100, including training a zero-TOML
repository with both transposed convolution dimensions. The case covers a
grouped module with `output_size` and a functional call where dilation permits
output padding at least as large as the stride. Compute Sanitizer reported zero
errors across 45 cases, including each combination of aligned and shifted
linear operands. [Hardware checks](dense-fp32-results.json)

The BatchNorm and convolution-gradient changes passed 5,710 local tests and
all ten repository integrations on Modal A100. The running-state fixture
checks fixed and cumulative momentum, repeated calls to a shared layer, and
a functional BatchNorm call. A separate A100 check exercised two outstanding
autograd tapes, restored a checkpoint, and reproduced the next training step.
All 28 checkpoint unit tests passed after the restore fix. Compute Sanitizer
reported zero errors across 61 kernel cases, including split depthwise weight
gradients with stride and dilation.

The BF16 model route passed 5,714 local tests, all eleven A100 repository
integrations, and 63 Compute Sanitizer kernel cases with zero errors. The new
repository check compiles and replays an odd-shape, 35-batch PyTorch model
with independently rounded forward and backward products. It uses three
representative batches and the standard verification tolerances.

The tiling and assisted-discovery update ran the full local suite with CUDA
tools. Of 5,731 tests collected, 5,719 passed and eleven GPU-only cases were
skipped locally. One invalid-output regression exposed a change in validation
order. Restoring that order passed the affected test and all 155 accompanying
tests in the focused rerun. All eleven A100 repository integrations passed.
Compute Sanitizer reported zero errors across 66 cases, including a tiled
transpose with partial tiles across two batches and the promoted long-K GEMM.
The zero-TOML tabular regressor also passed 156 A100 checks. A mocked Nemotron
response recovered a missing constructor contract and passed three A100
inference checks. [Timing and test record](bf16-tiling-results.json)

The gather update passed 5,727 local tests. An additional gather unit test
verified an int64 lookup from a registered buffer feeding an embedding.
All twelve GPU-only repository integrations passed on A100. The new
zero-TOML case covers training and replay with repeated indices and verifies
device error reporting and recovery when indices change at the same address.
Compute Sanitizer reported zero errors across 74 cases, including oversized
and negative indices for FP32, int64, and Boolean gathers and both derivative
kernels. [Gather validation record](gather-results.json)

The shared-column update passed 5,731 tests in the full local suite and 111
focused tests after grouped reads were added. All thirteen A100 repository
integrations passed before grouped reads. The final version passed both
gather integrations again, including training and replay with repeated indices
and a 35-column tail. Compute Sanitizer reported zero memory errors across
77 cases. Racecheck and Synccheck also passed the eleven gather cases.
[Shared-column validation record](gather-column-results.json)

The selected projection update passed 5,737 local tests and 117 focused
tests after final tuning. All fifteen A100 repository integrations passed.
The two new cases compile and replay a zero-TOML rank-three model in inference
and training. Both passed again with the final whole-depth kernel. Compute
Sanitizer reported zero errors across 85 memory checks. Racecheck and Synccheck
passed eight selected projection cases covering biased and bias-free kernels
with valid and invalid full-width indices. [Selected projection validation](selected-linear-results.json)

CUDA Compute Sanitizer reported **zero errors** on Modal A100 across four
FP32 linear shapes, including `2048×2048×2048`, and twelve ragged gradient
cases. A ragged training fixture also passed 12 checks on `compile --verify`
and 12 on `run --verify-application`. [Hardware results](modal-results.json)

## FP32 index reductions

`argmax` and `argmin` return int64 positions for contiguous FP32 inputs. The
kernel compares value and position so ties choose the earliest index across
threads and tiles. A narrow strided reduction lets a warp work on several
neighboring output columns. For sufficiently wide rows at small batch sizes,
separate blocks scan 1,024-element tiles and a second kernel combines their
winners. This keeps batch-one vocabulary selection from depending on one
block reading the entire row.

The comparison timed resident inputs on A100 SXM4 40 GB using nine paired CUDA
event samples and eight calls per graph. The initial and tuned OpenAssembler
kernels, eager PyTorch, Inductor, and direct Triton all returned the exact
same indices for each benchmark case. Values below are median microseconds
per `argmax` call. [Samples, launch shapes, and sanitizer results](arg-extreme-results.json)

| Input shape | Axis | Initial OA | Tuned OA | PyTorch | Inductor | Triton |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `1 × 32769` | Last | 9.856 | 8.064 | 15.616 | 14.720 | 5.632 |
| `3 × 128257` | Last | 10.368 | 8.960 | 46.080 | 40.576 | 6.528 |
| `32 × 32768` | Last | 12.672 | 10.624 | 16.384 | 13.952 | 8.064 |
| `512 × 4097` | Last | 16.128 | 11.264 | 26.752 | 11.392 | 13.696 |
| `257 × 513` | Last | 8.576 | 5.888 | 7.808 | 3.968 | 3.584 |
| `4 × 67 × 97` | Middle | 22.528 | 6.016 | 16.256 | 9.984 | 3.840 |
| `129 × 31` | First | 4.736 | 4.736 | 24.192 | 13.952 | 3.200 |
| `3 × 8201` | All | 9.472 | 7.296 | 13.056 | 12.032 | 4.992 |

Smaller tiles were slower on the widest shapes in a separate sweep. The
published schedule kept 1,024-element tiles and used fewer threads to finish
short lists of winners. Compute Sanitizer ran 32 operator and shape cases
with two inputs each. Memcheck and Synccheck found zero errors, and Racecheck
found zero hazards. The cases include shifted allocations, ties, signed zeros,
infinities, NaNs, and unique extrema at the last position of a partial tile.

The zero-TOML token-router case verifies masked logits, int64 token IDs, and
the embedding chosen by those IDs through compilation and replay. The final
bundle passed nine checks at build time and nine at replay. [A100 build](https://modal.com/apps/qingyang-lucas-fang/main/ap-WFxLZMqIofzy8ILmoekN1m) · [A100 replay](https://modal.com/apps/qingyang-lucas-fang/main/ap-sBOUKOxK9CEYy1liTja6Uw)

CPU tests
also compile the emitted kernels, check `dim` and `keepdim`, and verify that
training differentiates the selected embeddings while gradients stop at the
router scores. [Repository test](../../../tests/test_arbitrary_repos_modal.py) · [CPU and compiler tests](../../../tests/test_model_arg_extreme.py)

Reproduce the operator timings from the repository root on an A100 with
CUDA, PyTorch, Inductor, and Triton available.

```bash
PYTHONPATH=. python -m exp.triton_parity.a100_review.bench_arg_extreme \
  --inductor --triton --out /tmp/oa-argmax.json
```

To inventory coverage across saved model outputs, pass their bundle
directories to the operator evidence tool. The report includes each lowered
operator's phase, tensor shapes and data types, the code identities observed
in the build and replay launch records, and any compilation error for a
directory without a compiled plan. The launch counts describe which
operations ran inside verified models. The isolated kernel cases establish
operator-level numerical results. [Bundle audit](../../../tools/model_operator_evidence.py)

```bash
PYTHONPATH=. python -m tools.model_operator_evidence \
  path/to/repo/output path/to/another/output --out /tmp/oa-operators.json
```

## Fused short-query attention

Native FP32 decode attention uses one launch for short caches and two for
longer caches. Each block computes the scores and probabilities for up to
64 keys, then writes either the final output or a weighted sum and its two
normalization statistics. The merge rescales each tile to the row maximum
before accumulating. This keeps the softmax stable and preserves a zero
output for fully masked rows. Grouped-query heads read the original compact
key and value buffers.

The operator benchmark compares resident inputs on NVIDIA A100-SXM4-40GB.
It uses paired CUDA graph replay and compares the tuned kernel with
OpenAssembler's materialized forward, PyTorch 2.7.1, Inductor, and the fastest
of three direct IEEE FP32 Triton tile sizes. All outputs passed the same
independent PyTorch CPU comparison. Values below are medians in microseconds.

| Batch × query heads × KV heads | Queries × keys | QK / V width | Mask | Materialized OA | Fused OA | PyTorch | Inductor | Direct Triton |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `1 × 8 × 2` | `1 × 33` | `64 / 64` | None | 22.02 | 7.81 | 26.88 | 18.56 | 5.12 |
| `1 × 8 × 2` | `1 × 257` | `64 / 64` | None | 44.54 | 13.31 | 31.87 | 23.30 | 7.17 |
| `1 × 8 × 2` | `1 × 2048` | `64 / 64` | None | 234.50 | 15.23 | 63.36 | 47.87 | 10.50 |
| `1 × 8 × 2` | `1 × 8192` | `64 / 64` | None | 931.71 | 31.23 | 133.12 | 113.54 | 17.02 |
| `4 × 16 × 4` | `1 × 2049` | `64 / 64` | None | 850.43 | 41.73 | 237.82 | 227.58 | 24.45 |
| `1 × 32 × 8` | `1 × 4097` | `128 / 128` | None | 1626.62 | 138.50 | 419.97 | 412.93 | 54.78 |
| `2 × 8 × 2` | `3 × 257` | `40 / 32` | Boolean | 51.71 | 14.98 | 49.66 | 27.39 | 7.94 |
| `1 × 4 × 2` | `4 × 1025` | `64 / 96` | Additive | 113.92 | 16.77 | 71.81 | 44.93 | 12.54 |
| `1 × 8 × 2` | `1 × 4097` | `64 / 64` | Causal | 493.18 | 2.69 | 103.30 | 80.51 | 4.99 |

The last row uses PyTorch's upper-left causal mask. A single query sees only
the first value, so the compiler emits a direct copy with grouped-head
addressing. The unmasked rows exercise the whole cache. The wider 128-feature
case still spends substantial time scanning and combining the values.

For `1 × 8 × 2` heads and 8,192 cached tokens, the sum of logical forward
temporaries dropped from 48.75 MiB to 264 KiB. The old forward produced
expanded keys and values, transposed keys, scores, scaled scores, and
probabilities. The fused forward produces tile statistics. These counts
sum intermediate tensor sizes once per allocation root and exclude the
model's inputs and outputs. [Timings, error bounds and workspace sizes](decode-attention-results.json)

The cached decode benchmark includes both cache appends, attention, and the
return of the updated caches. Every implementation returned bitwise-identical
key and value caches, plus attention outputs within the FP32 tolerances.
The Boolean row exercises a fully masked query. The timings are median
microseconds per complete step on A100-SXM4-40GB.

| Batch × query heads × KV heads | Cached keys after append | Mask | Materialized OA | Fused OA | PyTorch | Inductor | Direct Triton |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1 × 8 × 2` | 257 | Boolean | 51.33 | 19.20 | 46.98 | 27.65 | 13.18 |
| `1 × 8 × 2` | 2,048 | None | 247.17 | 24.58 | 72.96 | 53.50 | 18.94 |
| `1 × 8 × 2` | 8,192 | None | 974.46 | 54.27 | 151.04 | 126.08 | 34.69 |
| `4 × 16 × 4` | 2,049 | None | 894.34 | 90.50 | 271.49 | 248.45 | 56.83 |

The zero-TOML cached decoder passed nine CPU-reference checks during build
and nine during replay. The audit matched two `concat` launches and both
fused attention phases to their native artifacts on each of three iterations.
Memcheck, Racecheck and Synccheck each passed 16 operator cases with two
forwards per case. The cases include equal and grouped heads, shifted input
allocations, odd value widths, partial tiles and workspace reuse.
All 23 zero-TOML tests in the A100 repository suite passed on Modal.
[Cache-step samples, verification and sanitizer results](decode-attention-results.json)

On an A100 with CUDA, PyTorch, Inductor, and Triton available, run the operator
comparison or include the cache append and both returned cache tensors in
each timed step.

```bash
PYTHONPATH=. python -m exp.triton_parity.a100_review.bench_decode_attention \
  --inductor --triton --out /tmp/oa-decode-attention.json
PYTHONPATH=. python -m exp.triton_parity.a100_review.bench_decode_attention \
  --cache-step --inductor --triton --out /tmp/oa-cache-step.json
```

## Small batched einsum projections

The benchmark uses `torch.einsum("bnkj,bnij->bnki", points, transforms)`.
Each transform is applied to every point in its batch and view. The compiler
reads the original coefficient rows directly and produces the output with
one native kernel. The OpenAssembler materialized control uses a coefficient
transpose and a batched matrix product.

The table gives median CUDA-graph replay time in microseconds on
A100-SXM4-40GB. Inputs and outputs stay on the device. All paths use FP32
products and accumulation. The direct Triton column uses the fastest median
of its 64-, 128-, and 256-row tiles for each workload.

| Batch × views | Points per view | Output / input width | Materialized OA | Fused OA | PyTorch eager | Inductor | Direct Triton |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2 × 5` | 19 | `3 / 3` | 4.99 | 3.20 | 4.48 | 4.48 | 2.82 |
| `2 × 6` | 704 | `3 / 3` | 7.17 | 3.46 | 9.47 | 9.47 | 3.07 |
| `2 × 6` | 16,385 | `3 / 3` | 48.38 | 8.96 | 73.60 | 73.47 | 8.19 |
| `1 × 8` | 4,097 | `4 / 8` | 14.85 | 5.50 | 17.92 | 17.92 | 6.14 |
| `2 × 4` | 1,025 | `8 / 8` | 7.55 | 6.27 | 9.09 | 9.22 | 5.89 |

The fused path was faster than Inductor in all five cases and faster
than direct Triton in the four-output, eight-input case. The paired block
study selected blocks of 128 threads for the general path and 64 threads
for medium-sized eight-by-eight projections. A separate experiment that
shared coefficients with warp shuffles was slower for the eight-by-eight
case.

The repository test uses the offline discovery policy to find an example
input with a scalar scale factor. It verifies three training iterations
and replay without a TOML file, including gradients through a batched
projection and a diagonal extraction.
Memcheck, Racecheck, and Synccheck each passed two forwards on nine
shapes with shifted input pointers and workspace reuse.
[Timing samples, launch counts, and hardware checks](einsum-results.json)

```bash
PYTHONPATH=. python -m exp.triton_parity.a100_review.bench_einsum \
  --inductor --triton --out /tmp/oa-einsum.json
PYTHONPATH=. compute-sanitizer --tool memcheck --error-exitcode 73 \
  python -m exp.triton_parity.a100_review.bench_einsum --check-only --out /tmp/oa-einsum-checks.json
```
