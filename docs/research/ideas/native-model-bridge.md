# Native Python model graphs, autodiff and launch plans

Status: implemented

The December 1 [ragged embedding extension](../../compiler/gaps-ragged.md)
adds sum/mean `nn.EmbeddingBag` and functional forms with external int64
indices/offsets, empty bags and deterministic dense duplicate gradients.
The [experiment](../../../compiler_exp/ragged_embedding/README.md) preserves
the report's original recommender models and tolerances. Both original scales
pass three A100 updates and full AdamW state checks, accompanied by independent
native ownership and exact encoded-output audits. Backward work scales with
vocabulary × width × tokens; sparse aggregation efficiency, general indexing
and custom CUDA atomic/conversion coverage remain open.

The subsequent [original CUDA backward cycle](../../compiler/gaps-cuda-ragged.md)
validates the report's custom derivative and its four scalar/atomic forms.
Automatic custom-op graph insertion remains separate from that source-level
compilation success.

[Repeated kernel profiling](../../compiler/gaps-profiling.md) can audit the final N existing verified iterations, retaining per-contract samples/resources and separately labeled profiler-free whole-step samples. It adds no optimizer updates and establishes no speed ratio.

Unsupported FX nodes and later semantic/shape checks now include the user
forward file and line through recorded trace stacks. See
[semantic diagnostics](../../compiler/semantic-acceptance.md) and
[the supplied CPU coverage matrix](../../compiler/coverage-priorities.md) for
the earlier admission and evidence limits. The November 20
[model semantics extension](../../compiler/model-semantics.md) adds bounded
broadcasting, masked/causal SDPA, indexed models, CE/adaptive training and owned
cache sessions with separate hardware and CLI evidence.

The native model route captures a CPU `torch.nn.Module` factory with explicit
input shapes, lowers supported FX nodes and their derivatives to an OA launch
plan, and builds executable SM80 SASS/cubins through the native backend. CUDA
driver APIs launch the saved OA modules. PyTorch supplies CPU capture/reference
calculations, tensor storage, DMA and stream access. Inductor, Triton and vendor
compute libraries are not code generation or execution fallbacks.

## Contract and ownership

The graph subset covers FP32 Linear, ReLU, sigmoid, static sum/mean,
broadcast add/multiply, finite
scalar arithmetic, immutable reshapes, rank-two through rank-four permutations,
matmul/batched products, last-dimension softmax, tanh GELU, affine LayerNorm,
concatenation and slice derivatives. Batched products support FP32 and explicit FP16-RNE operands with FP32 accumulation;
rank-two through rank-four `matmul` now normalizes compatible batch axes through
explicit copies and equal-batch BMM; `bmm` itself still requires equal batches.
The [batch-broadcast contract and evidence](../../compiler/gaps-model.md) record
the extra memory cost and unchanged resource limits. The
[sigmoid/reduction extension](../../compiler/gaps-operators.md) records static
axis/keepdim, approximate sigmoid math, derivatives and independent A100/CLI
gates. The
symbolic backward graph includes input/weight/bias gradients, branch accumulation
and aliased parameters. Complete native training supports MSE or mean integer cross-entropy and plain
SGD (including momentum/dampening/Nesterov/decay/maximize) or explicit Adam/AdamW
with optional AMSGrad/maximize. The [optimizer policy dossier](../../compiler/gaps-optimizers.md)
records direct state/resume evidence and graph/fusion boundaries. Boolean/causal SDPA and dense int64-indexed
embeddings have the bounded contracts linked above.
The [complete checkpoint route](../../compiler/gaps-checkpoints.md) restores all
captured parameters/buffers, policy state, CPU RNG and explicit application JSON
at a completed boundary through Runtime and CompiledModel APIs.
Unsupported nodes report the offending FX node and fail before native execution.
This is bounded application compilation, not arbitrary Python or all ML frameworks.

The default numerical contract uses FP32 operands, accumulation, output and
master state. It preserves explicit multiply/add ordering in its baseline
matrix kernels. The optional `f16_rne_f32_accum` contract rounds each matrix
operand to FP16 RNE, uses OA matrix kernels with FP32 accumulation/output,
and prescribes straight-through cast derivatives. Its default separate packing
requires existing full-tile linear GEMM shapes for forward, dX and dW. Explicit
`tensor_packing = "dual"` additionally supports padded linear dimensions up to
512, including contiguous flattened rank-three inputs, and reuses both operand
layouts within each training iteration. Small BMMs use explicit FP16-rounded
operands stored as FP32; they preserve the half numerical contract. CPU reference formulas independently apply the declared
rounding to every product. It differs from unmodified autocast.

Every model bundle records exact shapes, strides/layout assumptions, dtype,
numerical policy, generated source, module hashes, every executable text section,
register count and launch. The runtime validates the complete graph inventory,
binds functions from the admitted cubins, reuses allocations and rejects changes,
wrong devices or stale tapes. Runtime workspace guards and poisoned replay detect
overwrites and missing writes. Deployment archives exclude PTX and vendor
reference cubins. The same worker/runtime is used locally, on Modal and over SSH.

Capture tags contiguous reshape operations separately from explicit clones.
The storage-view pass removes eligible copy launches and allocations without
changing arithmetic or gradient order. Direct parameter-root views retain
copies so SGD cannot retroactively change an exposed forward result. The
attention CLI example retains 44 safe views and drops 44 launches per update.
Two independent A100-SXM4-40GB workers measure complete resident-input attention,
LayerNorm and GELU inference at 1.711–1.735× the speed of OA's materialized-copy
baseline across three paired rounds each. Forward launches fall from 42 to 20
and private allocations from 105 to 61. The 16-invocation CUDA graphs exclude
capture, compilation, allocation and transfers. This comparison is entirely OA
versus OA and is not a NVIDIA performance result. Raw paired records and the
driver live in [the model experiment](../../../exp/native_models/README.md).

Guarded buffer reuse is opt-in with `reuse_storage = true` in the model
configuration or `compile_model(..., reuse_storage=True)`. A deterministic
exact-size liveness pass spans forward and backward together. Every alias
extends its real storage root; exposed outputs and all returned gradients remain
live through the region's end. Inputs/parameters, Tensor Core packing workspaces
and MSE helpers retain separate ownership. Inputs and outputs of the same
launch cannot overlap. The loader re-derives the complete persisted schedule
and rejects a changed assignment or lifetime. Reuse is bound to one CUDA stream.

The attention example explicitly enables this policy. Its private graph storage
falls from 59 buffers to 30 exact-size slots; including the MSE helpers, guarded
allocations fall from 61 to 32 and FP32 payload from 26,756 to 12,308 bytes.
All supported arithmetic and launch order are unchanged. The memory reduction
is measured separately from the view-pass inference timings above. The
[storage experiment](../../../exp/native_models/README.md) retains full-state
paired comparisons, isolated profiler audits and failed combined-process traces.

`compile_model` also offers a conventional PyTorch custom-autograd adapter.
External GPU loss/gradient accumulation/optimizer code can launch PyTorch kernels;
that interoperability interface alone does not establish complete OA ownership.
Use `CompiledModel.native_forward` for reusable OA-only inference and
`CompiledModel.native_train_step` or the configured native training route for
the full OA loss/backward/update scope. Explicit external derivative seeds must
be contiguous CUDA FP32 tensors. Separate outstanding autograd invocations own
separate tapes; the lower-level reusable Runtime supports one outstanding tape.

## Repository configuration and reproduction

Adapt [the residual MLP example](../../../examples/native_model/openassembler.toml):

```toml
[model]
entrypoint = "model.py"
factory = "create_model"
input_shapes = [[17, 8]]
math = "fp32"
mode = "training"
loss = "mse"
optimizer = "sgd"
learning_rate = 0.01
steps = 3
build_backend = "modal"
```

The factory must return a CPU FP32 Module and can import project modules.
An explicit `[model]` selects the native model route in auto mode. Existing
CUDA/C/C++/PTX/typed-Python kernel files are separately compiled through OA;
unsupported native files reject the build. Host launch rewriting, general CMake
linking and arbitrary custom CUDA operators are not inferred from source discovery.

```sh
.venv/bin/python -m openassembler cnr examples/native_model --backend modal --verify
.venv/bin/python -m openassembler cnr examples/native_tensor_model --backend modal --verify
.venv/bin/python -m openassembler cnr examples/native_attention_model --backend modal --verify
.venv/bin/python -m openassembler cnr examples/native_mixed_repo --backend modal --verify
.venv/bin/python -m openassembler run examples/native_model --backend user@a100 --verify-application
.venv/bin/python -m pytest -q tests/test_model_frontend.py tests/test_model_kernels.py tests/test_model_runtime.py
python3.13 -m pytest -q tests/test_model_graph.py
python3 tools/check_docs.py
```

SSH requires a Linux A100, Python 3.12+, supported Torch and CUDA toolkit for
compilation; saved execution only needs the matching Torch storage runtime and
driver. Modal uses the pinned CUDA 12.8.1/PyTorch 2.7.1 image. This development
host has a separate Torch-enabled Python interpreter for optional CPU graph tests.

## Python use and deployment

```python
from openassembler.modelfront import compile_model, load_model
from openassembler.modelfront.frontend import export_model

compiled = compile_model(cpu_model, (cpu_example,), "model-output").cuda()
prediction = compiled.native_forward(cuda_input)
step = compiled.native_train_step(cuda_input, cuda_target, learning_rate=0.01)
compiled.close()
# Load without invoking a compiler or importing the original project:
restored = load_model("model-output").cuda()
export_model("model-output", "deployment.zip")
```

Deployment export enumerates only the plan, weights and admitted native modules;
it excludes references, PTX, caches and unrelated cubins. Including CPU source
for reference verification is explicit with `verification=True`. Configured
repository builds also bind source/configuration and all published artifact
bytes. Changed or missing required files reject before transport.

## Evidence and limitations

Earlier attention numbers in this section use their recorded FP32 configurations.
The shipped example switched to explicit half math on November 14; its new
validation and paired FP16 comparisons are recorded in the final section.

The initial production CLI compile and separate replay both pass a three-update
residual MLP full-output/loss/parameter-gradient/parameter gate on actual A100
workers. Subsequent replays additionally cover input gradients and poisoned
workspaces. Retained native graph evidence belongs under `exp/native_models/`;
runtime integer regression is independently recorded in
[the indexing dossier](runtime-integer-indexing.md). Tensor recipe controls are
under [the tensor experiment](../../../exp/native_model_tensor/README.md).

The API attention replay adds four complete updates with affine LayerNorm,
GELU and batched attention: 92 full checks pass against CPU Module/autograd.
A separate cached-decode proof compiles four exact past-length buckets and
feeds new-token cache outputs directly into the next bucket on A100. All 12
output/cache fields pass. Cache concatenation copies the existing prefix; this
is bounded cached execution, not an in-place KV allocator or production server.
Unknown cache shapes reject. Sources and all failures remain under
`exp/native_model_api`; the neural primitive cohort has 792 full checks against
independent formulas and explicit same-PTX controls.

These tests establish the supported native route and its correctness contract.
They do not establish faster-than-ptxas compilation, whole-model speed superiority,
general transformer training, distributed execution or production cached serving.
The FP32 baseline matrix kernels prioritize semantic coverage. Performance work
must retain complete precision-matched region costs, including packing,
reductions, updates and launch overhead, with independent paired measurements.

## Response to the independent whole-repository review

The [review response and frozen experiments](../../../exp/review_response/RESULTS.md)
reproduce the reported ownership-audit loophole and distinguish Python dispatch,
serial loss, matrix code generation and build diagnostics. Candidate experiments
were frozen under exp/ before production promotion.

Optional CUDA graph training replay preserves the OA kernel sequence and binds
input/target/parameter storage, learning rate and stream. Capture performs no
training update. The public Python method is:

    prepared = compiled.prepare_native_training(cuda_inputs, cuda_target, learning_rate=0.01)
    # Update input/target values in place on the same stream between iterations.
    step = prepared.run()
    prepared.close()

Alternatively load an exported native bundle with TrainingReplay.load from
openassembler.modelfront.replay. Returned result tensors borrow replay storage.
Pointer/layout changes, parameter replacement or external parameter mutation,
wrong streams and use after close reject. A configured training repository
selects this path with execution = "cuda_graph"; direct execution remains the
default. Both transports use the same implementation.

Two independent A100 campaigns each pass four complete changing-input updates,
bitwise against ordinary OA dispatch, with exact profiler activity counts.
Host-step gains are 6.89–8.98× for the small MLP, 11.19–15.66× for attention,
and 1.18–1.25× for the Tensor Core MLP, before changing loss kernels. These are
resident-input OA-versus-OA measurements including host submission and
synchronization; replay preparation is separate.

Ordered MSE coalesces squared-product loads across one warp while retaining
increasing-index FP32 additions for exact counts 112, 136, 513 and 65539. A
separate 256-thread shared-tree reduction handles exactly 128×128 tensors; its
reduction association differs, so full-model comparison uses the documented
FP32 reference tolerance. Two independent A100-SXM4-40GB campaigns measured
3.61× FP32 and 5.90× FP16-RNE/FP32-accumulation full training-step replay gains
for 128×128 dense regression, with changed-input gradients, updated weights,
canaries, and direct PyTorch MSE checks passing. Other element counts retain
their existing policies. Exact-shape FP32 matrix dispatch also passes complete
training checks; a repeated A100-SXM4-80GB graph campaign with the combined
parallel-loss and exact-matrix dispatch measured 1.064–1.073× for tiny regression,
6.471–6.877× for dense FP32 regression, and 1.064–1.065× for attention. The
large dense gain comes mainly from replacing the serial 16,384-value loss, while
small-task gains reflect the exact matrix selections. Optional `sass_listings = false` omits textual disassembly;
paired fresh-output builds retain identical native cubin bytes and mandatory
ownership validation. Listing-enabled builds remain the default.

Native model bundles also use a content-addressed warm-build cache keyed by the
captured plan, generated OA kernel sources, compiler/toolchain identity, target,
and build options. An A100 build campaign measured 13.9–16.1× faster repeated
bundle materialization for both a scalar MLP and a Tensor Core MLP; refreshed
weights and corrupted-cubin rebuilds passed, and reference cubins were absent
from cache and hit outputs. CPU model capture and transport are outside that
cache measurement.

Profiler audits classify raw Kineto activities by category; names containing
memcpy or memset receive no compute exemption. The conservative event-list API
rejects all unaccounted CUDA events. Model reports now retain worker-local
capture/planning/bundle phases, graph preparation, CUDA stream event intervals,
profiled iteration indexes and observed per-kernel duration samples. Samples
from a profiled invocation are not steady-state performance distributions.

## Dual-layout training packs and padded linear dimensions

The explicit `tensor_packing="dual"` policy shares normal/transposed FP16
operand packs within one complete forward/backward iteration and refreshes them
on the next forward. A 32×32 shared-memory transpose with padded stride 33
coalesces the output stores. Allocation/binding plans distinguish logical
operands even when their FP32 storage slots are reused. The captured graph
contains fresh first-use packs every iteration, including after SGD updates.

[The November 14 experiment and production replays](../../../exp/pack_training/RESULTS.md)
measure an 8.5–9.5% complete-training gain for three independent 128×128
projections, with 45→32 launches and 18→5 pack launches. Other MLPs are
near-neutral or slightly slower; private packed storage also increases, so
separate packing remains the default. Optional zero padding plus a crop/bias
stage admits odd dimensions and flattened rank-three linear inputs up to 512
per logical matrix dimension. The 1024-wide captured-training stress fails its
gradient gate and is excluded. The later bounded FP16 BMM extension below
supersedes the earlier attention restriction; the later
[batch-broadcast normalization](../../compiler/gaps-model.md) extends its
formerly equal-batch frontend contract. Exact-bit pack tests, four-step training, poisoned
changed-input graph replay, profiler ownership and repository direct/replay
bridge checks are retained with the report.

## FP16 BMM and composed attention

The [November 14 campaign](../../../exp/attention_half/RESULTS.md) extends the
explicit half contract to BMM forward, dX and dW. Rank-three products require
matching batches. The later batch-broadcast frontend normalizes rank-two through
rank-four `matmul` into those same equal-batch products.
The flattened batch bound is 32 and every logical M/N/K is at most 512.
Larger products pack padded normal/transposed half layouts, use OA GEMM with
CTA-z byte strides and crop FP32 outputs. When M, N and reduction length are all
at most 64, exact software RNE rounding into FP32 workspaces avoids padded MMA
cost; this remains FP16 operand math. No vendor backend executes these products.

Attention composes those products with OA softmax, projections and layout
operators. Both derivative orientations have independent operand-rounding CPU
controls. Complete SGD checks cover changing inputs and poisoned CUDA Graph
replay; profiler kernel counts match OA launch ledgers. The LayerNorm/GELU block
has a declared `rtol=0.002, atol=0.0002` trajectory gate. Its earlier failure under
`atol=0.00002` is preserved; isolated products retain the tighter gate. This is
not an exact match to arbitrary autocast trajectories, fused/masked attention,
KV-cache half support, or a performance claim over NVIDIA/Triton.

## Exact model performance follow-up, November 19

The November 28 [whole-stack FP32 continuation](../../../exp/model_perf/RESULTS.md#november-28-whole-stack-fp32-performance-repair)
integrates measured warp reductions for CNN weight/bias gradients and spatial
pooling, plus an eight-output-per-thread SIMT tile for three exact linear
dimensions. Paired standard CNN training improves 38.071→4.613 ms and residual
MLP training 2.527→1.916 ms under the original FP32/MSE/SGD contracts. Complete
changing-input training, poisoned graph replay, FP64 kernel controls and saved
state/binary audits gate selection. All four original model rows still trail
Inductor; standalone native matrix tiles still trail Triton. Convolution
forward/input gradients, backward matrix tiling and the measured native/ptxas
code-generation gap remain open. The dossier keeps separate GPU variants,
direct-dispatch versus resident-graph boundaries and reproducible frozen sources.

The November 27 [kernel continuation](../../../exp/model_perf/RESULTS.md) repairs
workspace initialization/poisoning on nonblocking model streams, fuses FP32 bias
after selected tile64 products and composes a bounded three-projection graph.
The composed graph packs its three weights together, runs one 128×384 product
and applies the original bias/sum association. Exposed intermediates, backward
uses of those intermediates, different shapes and different sum orders retain
the original path. Full changed-input/weight inference, training gradients,
updates and graph replay gates accompany the production measurements. The
measured projection inference contract beats the frozen direct Triton arm;
training retains a substantial gap. Workspace growth and build/runtime
measurement boundaries are recorded in the dossier.

The subsequent November 26 [pack-reuse study](../../../exp/model_perf/RESULTS.md)
reuses a repeated row-major 128×128 FP16 operand pack within one forward call.
Identity includes the logical source, exact layout and conversion signature.
Each forward refreshes pack readiness. The three-projection inference workload
uses twelve launches after eliminating two repeated input packs. Other shapes
and transposed/backward packs retain their measured selection boundaries.

[The performance campaign](../../../exp/model_perf/RESULTS.md) admits small CTA
tiles for four FP16 full-tile products, parallel bias gradients for 128x128 and
128x256, and a warp-based 128x128 MSE. Precision and complete training gates are
unchanged; reduction association is checked under the existing FP32 tolerance.
Other shapes retain their existing policies. The transpose-pack alternative
remains unselected. Binary-only persistent-cache lookup now excludes nvdisasm;
listing builds still bind it, and hits retain complete artifact validation.
