# Exact model kernel performance improvements

## November 28 whole-stack FP32 performance repair

The independent diagnostic run `full-20261128T143746Z`, revision `b156c10`,
identified serial convolution weight gradients/reductions and poor GEMM reuse.
This continuation first tested replacements in `exp/model_perf`, then selected
the validated implementations in the ordinary model compiler. It preserves
the original CNN and residual-regression model sources, shapes, MSE, plain SGD
at 0.001, FP32 storage/compute and disabled TF32. The
[frozen source manifest](whole_stack_source/manifest.json) binds byte-identical
workloads and controls to that diagnostic; its [protocol](whole_stack_source/PROTOCOL.md)
retains the original numerical and measurement contracts.

### Implemented selection

> **Superseded (December 2026).** The shape-gated kernels below were replaced
> by shape-general implementations: register-tiled GEMM, deterministic
> reductions and implicit-GEMM convolution in
> [`kernels_general.py`](../../openassembler/modelfront/kernels_general.py) and
> [`kernels_conv.py`](../../openassembler/modelfront/kernels_conv.py). The
> campaign scripts that measured the shape-gated kernels were removed with
> them; their recorded evidence stays under `evidence/`.

The CNN experiment (`cnn_reductions.py`, removed) mapped four independent output reductions
to four warps per CTA. Each lane accumulates every 32nd term, followed by five
fixed butterfly shuffles. The production implementation (`kernels_conv_reductions.py`, removed)
selected only the four measured 3×3 convolution-weight-gradient geometries and
spatial/batch-spatial sums for NCHW `(2,12,23,29)` and `(8,32,32,32)`.
Stride/padding/dilation must be `(1,1)/(1,1)/(1,1)` for the convolution path.
Other geometries keep the preceding route. There are no atomics or extra
launches. Reduction association changes; the existing tolerances remain fixed.

The matrix experiment (`register_matmul.py`, removed) gave each thread eight ordered
FP32 accumulators, with a 32×32×8 CTA tile and 2,176 bytes of static shared
storage. The production implementation (`kernels_register_matmul.py`, removed)
selected effective linear `(M,N,K)` dimensions `(256,768,256)`, `(128,768,128)`
and `(256,256,768)`, including optional post-product bias. Separate multiply/add
instructions preserve K order; no FMA, TF32, FP16 conversion or Tensor Core
operation is introduced. Small, odd and neighboring shapes retain their old
selection. The measured biased native tile uses 74 registers, so broader
selection needs its own occupancy/performance gate.

### Complete training results

These are **paired incumbent/candidate measurements within each new worker**,
not ratios against the historical report's different GPU. CNN used
A100-SXM4-80GB UUID `479e5f48…`; residual regression used A100-SXM4-80GB UUID
`109c0fa8…`. Torch is pinned to 2.7.1+cu128, Triton to its 3.3.1 dependency,
and ptxas is 12.8.93. Full GPU names, UUIDs and tool outputs are retained.

| Original workload | Incumbent OA direct ms | Selected OA direct ms | Speedup | Selected OA graph ms | Inductor direct / graph ms |
|---|---:|---:|---:|---:|---:|
| CNN small | 6.849 | 1.545 | 4.43× | 0.823 | 1.177 / 0.107 |
| CNN standard | 38.071 | 4.613 | 8.25× | 4.472 | 1.247 / 0.171 |
| Residual MLP small | 1.753 | 1.706 | unchanged kernel selection | 0.248 | 1.363 / 0.094 |
| Residual MLP standard | 2.527 | 1.916 | 1.32× | 1.356 | 1.581 / 0.161 |

The [final CNN record](evidence/cnn-integrated-20261128T151513Z.json) and
[final residual record](evidence/matrix-model-20261128T151515Z.json) include
both native arms, both identical-source ptxas controls, eager and Inductor.
Standard resident training improves from 37.884 to 4.472 ms for CNN and
1.907 to 1.356 ms for the residual model. Launches remain 32 and 26 per step,
respectively. Small residual differences are timing variation with identical
selected binaries. OA still trails Inductor in all four model rows.

Direct times are medians of 15 randomized, synchronized complete training
calls, including host dispatch. Resident times are medians of three round
medians, each with 15 randomized samples and three captured updates per sample.
Both timing modes compute input gradients as well as parameter gradients and
updates. Parameters reset before each timing mode. Compilation, allocations,
capture, transfers, validation and profiler work are outside these intervals;
raw build durations remain in the envelopes. These are resident-input costs.

### Standalone matrix controls

The [final guarded matrix campaign](evidence/matrix-integrated-20261128T151735Z.json)
used a separate A100-SXM4-40GB UUID `bcd21603…`. Values are µs, medians of three
round medians with 15 randomized samples of 16 captured calls. Unbiased rows
below compare the original fixed Triton IEEE-FP32 product and cuBLAS with TF32
disabled. All six arms also pass three biased products; those Triton/cuBLAS
controls include a separate post-product bias launch and are labeled in raw data.

| M,N,K | Incumbent OA | Selected OA | Selected PTX + ptxas | Direct Triton | cuBLAS |
|---|---:|---:|---:|---:|---:|
| 256,768,256 | 372.480 | 45.184 | 23.360 | 29.632 | 12.288 |
| 128,768,128 | 126.208 | 28.096 | 14.656 | 16.128 | 9.152 |
| 256,256,768 | 374.720 | 121.984 | 60.096 | 81.920 | 17.472 |

The first anchor improves **8.24×**. Native OA still trails Triton on these
anchors. Identical candidate PTX through ptxas beats the frozen Triton arm,
while native OA takes about 1.9–2.0× the ptxas time. This isolates a remaining
native instruction/scheduling gap after improving the algorithm. It does not
admit ptxas as a production fallback or establish a general library result.
Earlier A100-80GB PCIe runs are retained separately and are not pooled.

### Validation, reproduction and remaining work

The [FP64 reduction gate](evidence/cnn-kernels-20261128T150043Z.json) passes
110 changing-input direct/replay checks over 11 contracts, including an odd
held-out geometry. The final matrix gate passes 600 checks over ten biased/
unbiased contracts in six arms, with random, zero, integer, cancellation and
dyadic-offset patterns, poisoned outputs, guarded operands and input immutability.
Complete model gates cover four changing-input updates and four poisoned actual
graph replays, with a deliberately delayed legacy stream, for each scale and
each native/ptxas arm. They compare full predictions, loss, input/parameter
gradients and updated weights against independent CPU autograd/reference state;
direct SGD step/state, canaries and immutable inputs/targets are checked too.
The model tolerance stays `rtol=2e-4, atol=2e-5`; standalone kernels retain
FP64 expectations with `rtol=1e-4, atol=1e-5`.

The [independent archive audit](evidence/whole-stack-perf-audit-20261128.json)
checks 1,920 model field records, reloads 7,932,376 snapshot elements, checks
native and ptxas binary text/register identities, regenerates emitted candidate
sources and recomputes all medians. Kineto audits match exact native/control
names and counts with no unknown compute kernels. The
[CUDA test worker](evidence/cnn-tests-20261128T152138Z.json) passes 179 tests,
including the original 12 workload contracts and new selection/native arithmetic
tests, using the retained frozen source transport. The full shared-checkout
CPU suite passes **4,699 tests with 16 skips**. Documentation and final source
gates are bound in the
[validation record](evidence/whole-stack-perf-validation-20261128.json).

The [evidence index](evidence/whole-stack-perf-20261128.json) retains preliminary
runs as well as final ones. Early model runs lacked ptxas controls or timed
Torch input gradients; their comparator timings are superseded by the final
records above. An initial unrestricted pytest collection entered archived
transported tests under the ignored diagnostic directory and failed without
Torch. The final CPU suite excludes that directory; its original contracts
are covered by the separate CUDA worker. The collection failure and recovery
are described in the validation record. The original report and its raw run
are unchanged.

Reproduce from the repository root:

```sh
modal run exp/model_perf/modal_run.py --phase cnn-tests
python -m pytest -q --ignore=tests/whole_stack_tests
```

The `cnn-kernels`, `matrix-*` and `cnn-integrated` phases and the
`audit_whole_stack_perf` audit measured the retired shape-gated kernels and were
removed with them. Current whole-stack comparisons against eager PyTorch and
Inductor/Triton run through `exp/triton_parity/run_modal.py`.

Remaining priorities are concrete. Standard CNN profiler activities are now
dominated by convolution input gradients (~2.51 and 0.53 ms) and the second
forward convolution (~0.90 ms); these are single profiled-invocation activities,
not steady-state distributions. Residual training still has unoptimized
backward matrix shapes. OA native scheduling/register use must close the
candidate PTX/ptxas gap. Automatic model coverage, arbitrary reduction
geometries and broad matrix selection are not expanded by this performance work.

## November 27 stream repair and composed projections

The continuation repairs a demonstrated cross-stream workspace race and
integrates two execution optimizations through the ordinary model compiler.
The measured three-projection inference task now beats the frozen direct
Triton arm. All figures below describe resident GPU work with explicit FP16
RNE operands, FP32 accumulation/storage and the original FP32 bias/sum order.

### Stream-ordered initialization and poisoning

The driver's legacy `cuMemsetD8` call can return before its work completes on
the default stream. The [delayed-stream probe](evidence/memory-order-20261126T155148Z.json)
observed old bytes from an independent nonblocking stream at all three tested
sizes. A [complete model reproduction](evidence/runtime-memory-order-20261126T155329Z.json)
then delayed that legacy stream before workspace poisoning. The retained
implementation overwrote all 16,384 prediction elements after forward in each
of three trials. Stream-ordered poisoning passed every element in all three.
The [integrated reproduction](evidence/runtime-memory-order-20261126T155651Z.json)
repeats the failed/repaired comparison through production.

`Driver.memset_async` now enqueues work on the owning model stream. Runtime
guard initialization, workspace poisoning and optimizer-state zeroing use that
entry point. Research comparator buffers also initialize on their consumer
stream. The existing legacy helper remains available for its other callers.
The [policy audit](evidence/stream-memory-continuity-20261126.json) preserves
all 49 installed policies across 98 retained native sessions before source
identities are rebound. Native instruction generation is unchanged by this
driver API addition.

This repairs an independently reproduced ordering defect in the same poison
path implicated by the earlier incomplete failure report. That older report
has no full failure inputs, so its precise numerical symptom cannot be
retrospectively attributed. The new failed/repaired reproducer and later
deliberately delayed-stream training gates provide the repair evidence.

### Bias epilogues and one wider product

For the three admitted tile64 linear shapes, the bias epilogue performs the
same FP32 addition after the tensor accumulator becomes ready. It removes a
separate output read/write and launch. A
[complete standalone check](evidence/bias-epilogue-20261126T160033Z.json)
passes 54 direct/replay cases across the three shapes, including zeros,
integers, random finite inputs, cancellation, dyadic common offsets and
exceptional bias values. Fused outputs match the separate product/bias path
exactly under the NaN comparison convention. Existing HMMA drains and async
copy synchronization remain intact.

The subsequent composition matches exactly `q(x)+k(x)+v(x)` with three biased
128×128 projections and a 128×128 input. It packs the three weights in one
launch, computes a 128×384 product, then adds each bias and sums the three
columns in the original order. Input packing is shared. The resulting forward
has four launches, compared with nine after the bias epilogue optimization.
The matcher rejects exposed intermediate results, backward consumers of those
intermediates, different shapes/types/packing and different sum orders.
Training keeps its original backward graph and update policy.

The [staged composition experiment](evidence/projection-composition-20261126T160744Z.json)
passed complete changing-input/weight inference and measured 15.51 µs versus
the direct Triton arm's 19.25 µs on A100-SXM4-40GB. Production then passed
inference and complete training across all four storage configurations in a
[delayed-stream stress campaign](evidence/composition-stress-integrated-20261126T161045Z.json),
an [independent seed confirmation](evidence/composition-confirm-integrated-20261126T161327Z.json)
and the [final matched-control campaign](evidence/composition-final-integrated-20261126T161422Z.json).
These workers retain separate UUIDs and absolute times.

Final timing uses A100-SXM4-40GB, Torch 2.7.1+cu128, Triton 3.3.1 and CUDA
toolkit 12.8. Values are medians of three round medians, with fifteen randomized
samples per round and four resident invocations per CUDA Graph. All intervals
are µs. Both ptxas controls use their corresponding OA source and allocation/
launch schedule, confirmed against independent profiler ledgers. Compilation,
capture, allocation, CPU validation, transfers and delivery are excluded.

| Task, views/reuse enabled | Prior OA with fused bias | Composed OA | Matched composed PTX + ptxas | Direct Triton | Launches |
|---|---:|---:|---:|---:|---:|
| Three-projection inference | 35.42 | 15.38 | 14.03 | 19.23 | 9→4 |
| Three-projection training | 160.01 | 139.61 | 111.15 | 74.09 | 40→35 |

Inference improves **2.30× over the preceding OA path** and **1.25× over this
Triton arm**. With views/reuse varied, composed inference medians range from
15.38 to 15.52 µs against Triton's 19.23 to 19.39 µs in the same paired rows.
Training improves about 1.15× over preceding OA while remaining about 1.88×
slower than Triton. Broader graph shapes and dense-MLP training require their
own performance validation.

All eight final configurations pass six direct iterations and six actual
captured replays in five arms. Inputs/targets change every iteration and
inference changes every weight after capture. Full prediction, loss, input/
parameter gradients, updated weights, immutable inputs and allocation guards
pass the original `rtol=0.002, atol=0.00002` gate. The stress run delays the
legacy stream before each OA poison. The
[independent snapshot audit](evidence/composition-audit-20261127.json) verifies
**3,840 field checks**, reloads snapshots covering **5,929,000 output
elements**, checks native code/resources/source hashes and recomputes every
timing median. Final profiler audits match both native and both ptxas launch
ledgers.

The full shared-checkout suite passes **4,668 tests with 16 explicit skips**.
The final focused source checks pass **49 tests**, and the CUDA/Torch worker
passes **64 tests**, including the composition admission and bias ABI cases.
The [validation record](evidence/stream-bias-validation-20261127.json) binds
the delivered kernel/runtime sources to these gates and retained hardware
records.

### Costs, failed controls and scope

With storage reuse, private guarded allocations grow from 723,012 to 985,188
bytes, an extra **262,176 bytes**. Without storage reuse they grow from
1,181,988 to 1,444,164 bytes. A single final inference build pair measured
4.063→4.178 seconds. At its paired 20.04 µs steady-state saving, that observed
additional build cost corresponds to roughly 5,742 invocations. Startup and
tuning are outside this calculation. Build samples are observations, not a
portable break-even guarantee, and Triton upfront cost was not measured at the
same boundary.

The first bias prototype failed a canary gate because its bias/output parameter
order disagreed with the launch ABI. The corrected prototype and production
tests explicitly check that ABI. An initial common-offset numerical stress
case matched fused/unfused outputs exactly but failed the existing near-zero
CPU-reference tolerance. It remains retained as a limitation of that stress
case. The later dyadic-offset fixture permits an exact independent FP32
reference without changing tolerance. An early composition harness selected no
candidate because it expected a different source-step order. The corrected
harness requires the composition matcher to apply before it can time a result.
Failed and no-op envelopes receive no speedup claim.

The [evidence index](evidence/kernel-study-20261126.json) retains source-bound
success/failure envelopes, snapshots/archive identities and test logs. Raw
archives stay under ignored `runs/`. Concurrent installation/CLI/UI work in the
shared checkout is outside this kernel study. The tensor dependency scheduler,
general projection geometries, embedding gradients and tiled attention remain
separate research projects.

## November 26 kernel-research continuation

The first completed changes from the attached agenda are bounded forward pack
reuse and a cheaper allocator interval scan. The experiments started under
`exp/model_perf/` and were repeated through production after integration.
The checkout also contains concurrent Boolean-storage, documentation and
Conv2d work. Each remote envelope retains the exact compiler source hashes it
consumed. The final worker's production sources match the delivered sources.

### Repeated projection operand packs

The separate-pack runtime now retains a repeated row-major 128×128 FP16 pack
within one forward call. Its key includes the logical source, layout and
conversion signature. The runtime clears readiness on each forward, including
captured graph construction. The resulting graph refreshes every retained
pack on replay. The measured projection model shares its input across Q/K/V
products, eliminating two conversion launches. Unique packs, other matrix
shapes and backward/transposed layouts keep their existing execution paths.

The staged [A100-SXM4-40GB experiment](evidence/pack-reuse-20261126T074320Z.json)
measured 43.75→39.42 µs, with 14→12 launches. An independent
[integrated A100-SXM4-80GB replay](evidence/pack-reuse-integrated-20261126T074559Z.json)
measured 41.19→37.08 µs with storage views/reuse enabled. These workers retain
their separate absolute timings.

The final [A100-SXM4-40GB confirmation](evidence/pack-reuse-integrated-20261126T083532Z.json)
uses Torch 2.7.1+cu128, Triton 3.3.1, CUDA toolkit 12.8 and driver 620.70.06.
Each row below is the median of three round medians from randomized resident
CUDA Graph samples, fifteen samples per round and four invocations per graph.
All values are µs. Build, allocation, CPU capture, transfers and delivery are
outside these GPU intervals. Speedup is incumbent OA time / production OA time.

| Storage views | Buffer reuse | Incumbent OA | Production OA | Incumbent PTX + ptxas | Reuse schedule + ptxas | Triton | OA speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| On | On | 44.18 | 39.90 | 40.76 | 36.65 | 19.34 | 1.107× |
| On | Off | 44.11 | 39.72 | 40.87 | 36.58 | 19.35 | 1.111× |
| Off | On | 44.01 | 39.74 | 40.58 | 36.48 | 19.38 | 1.108× |
| Off | Off | 44.26 | 39.83 | 40.98 | 36.54 | 19.33 | 1.111× |

The matched ptxas arm compiles the identical OA PTX and uses the same pack
allocation/binding/launch schedule. Independent trace audits confirm twelve
launches for both selected schedules. Production OA remains about 2.06× slower
than direct Triton and 1.09× slower than matched-schedule ptxas on the first row.
The dense MLP has no repeated forward operand pack to remove and its 32-launch
training control remains near neutral. Workspace allocation bytes remain the
same on these plans.

Each final configuration passes six direct iterations and six actual captured
replays across incumbent OA, production OA, incumbent ptxas, scheduled ptxas and
Triton. Every replay changes inputs and targets. Inference also changes every
weight in place after capture. OA workspaces are poisoned before subsequent
checks. The gate compares complete predictions, losses, input/parameter
gradients and updated training weights against CPUReference, with the original
`rtol=0.002, atol=0.00002` policy, input immutability and allocation guards.
Independent profiler names/counts match the runtime ledger before timing.

A further [A100-SXM4-40GB replay](evidence/pack-reuse-integrated-20261126T084247Z.json)
passes the same eight configurations with per-field hashes and error counts.
Its [independent local audit](evidence/pack-reuse-complete-state-audit-20261126.json)
checks all **2,880 field comparisons** and reloads complete snapshots covering
**7,239,720 output elements** from one direct step and one captured replay per
arm/configuration. It also verifies native modules/text/registers, paired
sample order, all raw interval medians and profiler launch counts. The 64 MiB
raw snapshot/build archive remains in the ignored run directory, with its hash
retained in the audit and evidence index.

### Allocator compile cost

The interval scan traverses instructions in increasing order. A value's first
visit sets its start, and every subsequent visit sets its latest endpoint.
Streaming definitions, uses and CFG live-out values removes temporary lists,
repeated dictionary lookups and min/max comparisons. The spill selection,
pressure schedule and emitted native program retain their previous choices.

The [staged scan experiment](evidence/kernel-study-allocator-intervals-experiment.json)
preceded production changes. The [integrated warm-generation record](evidence/kernel-study-allocator-integrated.json)
retains three randomized paired samples with parsed PTX and a warm encoder on
the development Mac with Python 3.14.5. Concurrent host work limits throughput
comparisons. These are seconds of code generation.

| Fixture | Prior scan | Production scan |
|---|---:|---:|
| scalar96 | 2.360 | 1.574 |
| pred24 | 0.227 | 0.178 |
| group4_auto | 23.017 | 12.941 |
| no_pressure | 0.000420 | 0.000391 |
| impossible_groups | 0.000690 | 0.000594 |

The [cold subprocess observations](evidence/kernel-study-allocator-cold.json)
include fresh parsing/encoder creation, with one sample per arm. They measure
3.48→2.58 seconds for scalar96 and 29.96→16.13 seconds for group4_auto.
The [toolkit build worker](evidence/allocator-build-20261126T082620Z.json)
also compares four complete builds including ptxas/container packaging. Its
single baseline/current pairs measure 11.03→6.57 seconds for scalar96,
0.94→0.72 for pred24, 93.77→47.22 for group4_auto and 1.96→1.45 for pressure_tight.
All four complete cubins match byte-for-byte. These observations have separate
measurement boundaries and provide no kernel-execution speedup claim.

All [48 fixture/optimization-level comparisons](evidence/kernel-study-allocator-all-integrated.json)
preserve complete code, controls, labels, exit offsets, encoded words,
registers, local frame/spill resources and impossible-pressure diagnostics.
The [policy continuity audit](evidence/allocator-continuity-20261126.json)
additionally matches all 44 installed GEMM contracts and five rowwise policies
against 98 retained executable sessions. Dispatch identities were rebound only
after this audit, preserving measured policies and original timing evidence.

### Negative controls and remaining uncertainty

The [early pressure-scheduling experiment](evidence/kernel-study-allocator-experiment.json)
accelerated recoverable-pressure fixtures but increased compile cost for
spill-heavy controls. The streaming scan was selected independently of that
candidate. The native FP16x2 conversion experiment passed exact packed-byte
checks for signed zeros, subnormals, ties, infinities and signed canonical NaNs.
Its completed dense-training row showed only about 0.5 µs improvement. Its
overall envelopes failed before full campaign completion, so that conversion
remains experimental.

Retained failed attempts include a reserved PTX register name, a graph-capture
stream mismatch and incomplete profiler launch traces. Fresh workload
processes and explicit stream capture resolved those harness issues.
One [later incumbent dense-control failure](evidence/pack-reuse-integrated-20261126T082620Z.json)
reported a large prediction mismatch with views disabled and buffer reuse
enabled. Its original log lacks the iteration/input dump needed for complete
isolation. An [isolated replay](evidence/pack-reuse-debug-integrated-20261126T082958Z.json)
with the same seed/configuration passed, followed by the expanded final
six-direct/six-replay campaign. The earlier numerical failure remains
unexplained and excluded from performance admission. It is retained as an
open control issue alongside the successful final gates.

The final local full suite passes **4,654 tests with 16 explicit skips**. The CUDA
worker passes **118 focused tests**. Final schedule/runtime/dispatch checks pass
**75 tests with one explicit skip**, including duplicate-input identity and the unique/unmeasured-shape
boundaries. The [evidence index](evidence/kernel-study-20261126.json) preserves
raw envelopes, partial results from failed runs, compile samples and archive
hashes. Other agenda items, including tensor rescheduling, parallel embedding
gradients and tiled attention, remain open research.
The [final validation record](evidence/kernel-study-validation-20261126.json)
binds these completed scopes to current sources, tests, hardware envelopes and
the retained control limitation.

November 19, 2026. The user review correctly identifies dense backward and
reduction overhead. The frozen current-revision feature inventory now passes
both tests unchanged; the reported stale retired-application rule is absent.
The earlier ML suite prose was corrected: OA beats its manual PyTorch CUDA
operator schedule on dense FP16 and projection inference, while dense FP32
remains slower. Original numeric rows and comparator definitions are preserved.

## Research and selected implementation

The initial ablation keeps precision, shapes, complete task semantics and gates
fixed. On A100-SXM4-40GB, changing the existing 128x128 output tile to 64x64 for
four small FP16 products reduces the full dense training step from about
236 to 184 microseconds. The isolated forward interval falls from 41 to 27
microseconds, and backward from 117 to 91. Projection inference falls from
68 to 44. The separate 32x32 shared-memory transpose-pack candidate passes
correctness but is slightly slower (about 242 versus 236 microseconds for
training). It is rejected. Coalesced stores alone do not establish a speedup.

Two reduction changes then remove another bottleneck. Bias gradients of exactly
128x128 and 128x256 split rows among four warps and reduce their column partials
through shared memory. A 128x128 MSE uses 1,024 threads, warp partials, one CTA
barrier and a final warp reduction. The 256- and 512-thread variants were also
measured; 1,024 threads won the standalone sweep and passed complete training.
Neither reduction uses atomics or removes synchronization dependencies.

The production implementation lives in `modelfront/kernels_training.py`:

- FP16 M/N/K = 128/128/128, 128/256/128, 128/128/256 and 256/128/128 select
  64x64 only when the existing model plan would select the 128x128 baseline.
  Other shapes, precision and already selected GEMM policies remain guarded.
  This changes model recipe selection, not the global standalone GEMM table.
- Bias gradients select the parallel reduction only for the two admitted shapes.
- MSE selects the warp reduction only for the previously admitted 128x128 loss.
- All other matrix/loss/bias shapes keep their existing paths. Packing, crops,
  layouts, master state and separate/dual policy semantics are preserved.

Reduction association changes, so references use the existing FP32 tolerance,
not bitwise identity. FP32 task gates stay rtol=1e-4/atol=1e-5; explicit FP16
operand tasks stay rtol=0.002/atol=0.00002. No tolerance or optimizer policy was
changed to admit a candidate.

## Correctness and admission

Before promotion, five standalone patterns (normal, zero, constant,
cancellation and common offset) pass full outputs, changed outputs after graph
capture, allocation guards and input immutability for both bias shapes and all
loss variants: 40 checks. Four exact tensor shapes pass zero, integer, normal
and alternating patterns under both tiles: 32 checks, each including two
poisoned graph replays. Complete task admission checks four changing-input
direct steps and three poisoned changing-input replays, including prediction,
loss, dX, parameter gradients and updated weights. Independent profiler
activities must match OA launch names and counts before timing.

Randomized timing uses three rounds of 15 shuffled event samples, four resident
steps per graph. Compilation, setup, transfer and CPU delivery are outside
these intervals. Forward, backward and loss/seed are independently paired
intervals and are not summed to reconstruct the total. Standalone operator
samples use 16 repetitions; they do not represent entire model latency.

The first all-variant harness failed because the profiler audit had already
saved its trace before a second export. That harness error was fixed and rerun;
it is not a failed arithmetic result. Failed envelopes remain evidence.

## Integrated production confirmation

Final timings come from the isolated performance checkout based on `91e3f94`,
after unrelated edits appeared in the original shared checkout. Early production
runs that included those concurrent edits remain archived but do not serve as
the final admission. The final integrated run compares frozen pre-change
emitters against the integrated production implementation on the same worker.
All three paired rounds pass the unchanged complete-state/replay/ownership gates.

| Task | Frozen OA µs, round range | Production OA µs, round range | Paired speedup range |
|---|---:|---:|---:|
| Dense FP16 training | 234.77–235.14 | 127.99–128.23 | 1.835–1.835× |
| Projection inference | 67.79–68.25 | 44.14–44.21 | 1.534–1.545× |
| Dense FP32 training | 227.21–228.40 | 170.57–172.93 | 1.320–1.332× |

The FP16 independently paired backward interval is 150.21–150.46→74.54–74.74
microseconds, forward 51.82–52.00→33.73–33.97, and loss/seed
23.28–23.30→11.25–11.36. These intervals come from a different capture than the
full total; they cannot be added or compared as absolute values to the user's
older worker. Launch counts stay **32 / 14 / 18** for FP16 training, projections
and FP32 training. No reduction in host submissions is used to explain these
kernel improvements.

Final raw evidence: [paired integrated confirmation](evidence/integrated-20261119T150400Z.json)
and [plans/ledgers](evidence/isolated-integrated-plans-ledgers.json). Actual device:
A100-SXM4-40GB; UUID and driver 620.70.06 plus tool versions are retained. This
identifies the worker, not independent physical hardware for every prior session.

## Fresh four-arm comparison

This separate worker reruns the unchanged frozen task/comparator harness with
current production OA. Three rounds of 15 shuffled samples use four resident
steps per graph. Values are medians of round medians, microseconds. All four
arms pass four changing-input full-state checks before timing. TF32 is disabled.

| Task | OA | Direct Triton | New OA PTX + ptxas | Manual PyTorch CUDA ops |
|---|---:|---:|---:|---:|
| Dense FP16 training | 128.81 | 60.65 | 105.74 | 246.99 |
| Projection inference | 44.38 | 19.82 | 40.97 | 105.83 |
| Dense FP32 training | 168.85 | 98.61 | 86.87 | 115.22 |

OA remains **2.12× / 2.24× / 1.71× slower than Triton**, and
**1.22× / 1.08× / 1.94× slower than same-PTX ptxas**, respectively. Ptxas
compiles the newly selected OA PTX, so its latency also improves; comparing new
OA against only the old ptxas stream would overstate the backend improvement.
The manual operator schedule is not stock autograd or a direct cuBLAS search.
These results narrow the gap and do not establish OA superiority over NVIDIA or Triton.

| Dense FP16 region | OA | Triton | Same-PTX ptxas | Manual CUDA ops |
|---|---:|---:|---:|---:|
| Forward | 34.36 | 17.06 | 31.87 | 75.66 |
| Loss and seed | 11.27 | 7.98 | 8.68 | 11.72 |
| Backward | 75.25 | 30.32 | 59.26 | 153.94 |
| Update | 9.96 | 9.52 | 9.76 | 9.87 |

These remain independently paired component intervals. The largest remaining
FP16 gap is still backward products/conversions, followed by forward packing
and composition. The rejected transpose-pack result argues against promoting
coalescing alone. Next candidates are producer-side packing/fusion with an
explicit liveness/layout contract, avoiding repeated source regeneration during
cache validation, and joint model tile/launch planning. Each needs its own
complete-task gate; this patch does not extrapolate to new shapes or fuse
operators without evidence.

[Final four-arm result](evidence/comparisons-20261119T150402Z.json) retains every
sample, gate, per-kernel trace duration, complete plan and executable hashes.
The older suite's per-kernel traces remain diagnostic, not distributions.

## Cache and other review observations

Binary-only cache keys now query only ptxas; requests for SASS listings still
include nvdisasm. A real cache miss and validated hit run with every nvdisasm
call forced to fail. Changed weights are refreshed, a corrupted cached cubin
is rebuilt, executable/source verification remains enabled, and donor cubins
stay excluded. A mock-backed regression also checks that the optional tool
is absent from binary-only identity lookup. This removes an unnecessary tool
dependency; source/plan generation and full validation can still dominate hits.

Replay-input rebinding is a separate defensive API observation. Supported replay
usage still changes values in place; this performance patch does not add a
new rebinding policy. Broader coverage work is deferred as requested.

Per-kernel standalone reduction timings are distributions. The four-arm model
suite still records one profiled invocation per arm for diagnostic per-kernel
durations; it does not provide steady-state distributions for every model
kernel. Compile backend/packaging/disassembly subphases remain bundled in the
shipped model report. This work does not claim to resolve those measurement gaps.

## Evidence and reproduction

See [README.md](README.md) for the pinned commands and survey scope. Successful
and failed envelopes include source hashes; generated bundles stay in local
ignored runs while compact outcomes and plans/ledgers are retained. GPU variant,
UUID, driver and tool versions are recorded in the new native campaign. The
existing four-arm suite retains its own metadata limitations and comparator
scope. Absolute times from separate workers are not pooled into a speedup.

The isolated binary-only cache gate measured a **4,430 ms miss / 593 ms hit**
for the dense FP16 plan, with a cache hit required to invoke no backend build.
This is one worker-local pair, not a cache speed distribution. The
[raw cache result](evidence/cache-20261119T150416Z.json) confirms missing-disassembler
operation, changed weights, corruption rebuild and donor exclusion. The pinned
[targeted regression worker](evidence/tests-20261119T150416Z.json) passes 121 tests.

Final local regression: **900 passed, 146 skipped**. The isolated checkout lacks
some generated probe corpus fixtures, and optional Torch scopes are unavailable
in the local interpreter; skips are not claimed as passes. The pinned Torch
worker separately passes 121 focused model tests. The feature-inventory tests
pass 2/2 unchanged. Documentation checks pass with 144 Markdown files and 82
catalogue entries after copying the primary checkout's existing ignored
compiler evidence into the isolated checkout. A clean Git-only checkout of the
base revision already lacks 16 referenced targets under ignored `compiler_exp/`
and `docs/compiler/research-plan.md`; this inherited documentation portability
problem is outside this performance patch. [Validation record](evidence/validation.json).
