# Whole-stack model coverage

The November 28 whole-stack diagnosis found graph-level operator and indexing
boundaries in the original forecasting, geometric-attention and token-decoder
models. This extension covers those shared foundations and retains the original
model shapes, vocabularies, loss functions and optimizers. The historical report
remains the reference for its original acceptance and performance measurements.
[Original diagnosis](../../tests/whole_stack_tests/report.md)

## Supported operations

| Operation | Contract |
|---|---|
| Subtraction and negation | FP32 tensor/scalar subtraction with broadcast gradients, and unary negation |
| Division | FP32 tensor/scalar true division with broadcast gradients, finite intermediates and nonzero denominators |
| Square | Tensor/function square, preserving repeated-input gradient accumulation |
| Square roots | `sqrt` and `rsqrt` functions/methods with explicit first-order derivatives. Positive normal inputs and finite derivative intermediates are required for the validated training domain |
| SiLU | Functional and module forms without in-place mutation, composed from sigmoid and multiplication |
| Chunk and split | Static positive chunk counts, split sizes or positive sections covering the selected dimension. Partial final chunks and tuple outputs are supported |
| Basic indexing | Static integers, positive-step slices, `None` and ellipsis, with source/output rank at most four and positive output extents |
| Cross-entropy | Existing mean cross-entropy with int64 labels, now using streaming stable warp reductions above 1,024 classes. Original label-range validation and tensor element limits apply |

Indexing and split results materialize contiguous tensors. Their derivatives
write zero outside the selected region and accumulate at graph joins. Source
mutation, advanced tensor/list/Boolean indexing, empty results and negative slice
steps remain unsupported. External inputs retain the existing contiguous-storage
contract. The feature preserves scalar FP32 arithmetic under both model math
policies. Matrix products retain their separately declared precision policy.

Cross-entropy computes row maxima, shifted exponential sums and gradients in
lane-strided loops. Register storage is independent of vocabulary width. Existing
small-width kernels remain available through the same emitter. Hardware validation
includes the original 2,048/4,096-class decoders and additional 1,025/8,193-class
loss checks. General softmax/attention width limits remain separate.

## Research and validation

Experiments preserve the initial eight source rejections, exact candidate
snapshots, independent eager-autograd controls, complete native/PTX output checks,
hardware outcomes and source identities. Numerical gates use the original report's
`rtol=2e-4` and `atol=2e-5`. The original input report and workloads receive no
mathematical substitutions. [Experiment record](../../compiler_exp/whole_stack_coverage/README.md)

The subsequent [ragged cycle](gaps-ragged.md) adds native sum/mean EmbeddingBag
and dense derivatives. The [CUDA backward cycle](gaps-cuda-ragged.md) admits the
original int64/FP32-atomic derivative. Remaining report priorities include
custom-op integration, wider storage/dtype/RNG
semantics and execution-region performance. Correctness coverage does not supply
new performance ratios for the historical benchmark.

## Recorded results

The six unchanged model cases previously rejected in the diagnosis now pass
three changed-input A100 training updates each, with **318 complete tensor/state
checks**. Both original decoder vocabularies remain 2,048 and 4,096. Six independent
profiler audits match the expected native launches. Additional primitive tests
pass **30 checks**, including strided slices, split tuple gradients and
1,025/8,193-class loss/gradient pairs.

Concurrent matrix-kernel work changed the current implementation selected for the
standard forecasting case. That case received a fresh three-update A100 run and
**57 additional state checks**. The audit uses that current run for its native
comparison, and retains the earlier run as historical evidence. Across the
three archives, **415 current native outputs** reproduce exactly. The audit also
recaptures the six original model graphs and requires matching plan structure.

Production model regressions pass **748 tests**, including **65 new focused
cases**. Independent PTX/native/poisoned execution passes **102 complete numerical
checks** with input immutability and allocation guards. Three stale rejection
controls now test unsupported ELU, advanced list indexing and mismatched CE label
shape. Numerical references and tolerances retain their original values.
[Production evidence](../../compiler_exp/whole_stack_coverage/production-audit-main.json)

Two hardware observers stopped outside the completed model training checks.
One omitted explicit gradient seeds during profiling. The next attempted to
poison primitive workspace before initialization. Their failed top-level reports
remain retained. The independent audit requires every model/step/state check
and profiler record, then combines them with the successful supplementary
primitive and current-kernel runs. The historical report's unsupported ragged
models are covered by the subsequent [ragged cycle](gaps-ragged.md); the original
CUDA bag derivative is covered by its [separate cycle](gaps-cuda-ragged.md).

The completed [integration record](../../compiler_exp/whole_stack_coverage/validation.json)
binds production/test sources and all evidence hashes. The installed-wheel gate
checks 132 packaged source identities and regenerates all 415 audited native outputs.
