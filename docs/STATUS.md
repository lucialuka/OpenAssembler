# OpenAssembler status

Last reviewed 2026-12-20. Target: NVIDIA A100 (`SM80`) only. Every launched GPU
kernel is OpenAssembler-generated SASS; there is no Triton, Inductor, `ptxas`, or
cuBLAS fallback in the production route.

| Area | Current state | Evidence |
|---|---|---|
| Whole-model speed vs Inductor | Latest MobileNet inference reached `3.43×`, `2.31×`, and `0.89×` Inductor speed at small, standard, and large scales; standard MobileNet training reached `1.27×` with running-state checks (`0.48×` large; `0.61×` large CNN Energy). On the wider 10-repo × 3-scale suite (`54/60` initial), small/standard models match or beat Inductor on `9/10` inference (`9/10` small, `6/10` std training) and large inference passes `10/10` correctness gates. | [Benchmarks](research/BENCHMARKS.md) |
| Cached decode speed | At `8,192` keys, fused short-query FP32 attention took `31.23 µs` (vs `931.71 µs` unfused). Full cache append + attention took `54.27 µs` on OA, `126.08 µs` on Inductor, and `34.69 µs` on direct Triton. | [Benchmarks](research/BENCHMARKS.md#4-fused-attention-kv-cache-decode--torcheinsum-projections) |
| Small batched projections | At `16,385` points per view, fused FP32 `torch.einsum` took `8.96 µs` vs `48.38 µs` unfused OA, `73.47 µs` Inductor, and `8.19 µs` direct Triton. | [A100 einsum evidence](../exp/triton_parity/a100_review/README.md#small-batched-einsum-projections) |
| Shortlists, indexing & `argmax` | Selected `Linear + gather` (`512×8192×512`, `16` picks) runs in `30.59 µs` fwd (`326.14 µs` Inductor) and `326.40 µs` full MSE+SGD (`860.42 µs` Inductor; beats Inductor on `6/7` shapes); `argmax` (`3×128,257`) runs in `8.96 µs` (`40.58 µs` Inductor); tiled MSE (`262,144`) runs in `7.55 µs` (`16.00 µs` Inductor). | [Benchmarks](research/BENCHMARKS.md#5-shortlists-indexing-argmax--loss-kernels) |
| Model coverage & discovery | Linear/`matmul`/static rank `0–8` `einsum`, grouped/depthwise `Conv1d`/`Conv2d`, grouped `ConvTranspose1d`/`ConvTranspose2d`, pooling, ~20 activations (`inplace=True`), LayerNorm/RMSNorm/GroupNorm/InstanceNorm/`BatchNorm1d/2d/3d` (training running state + eval), `argmax`/`argmin`, `gather`, `index_select`, MHA/SDPA (`enable_gqa`, additive masks, short-query decode), Philox dropout RNG, `EmbeddingBag`, MSE & N-D CE, SGD/Adam/AdamW + LR schedules + `clip_grad_norm`, `custom_op`, and `--discovery-assistant` (`17/17` held-out recovery). | [Model operators](reference/MODELS.md#supported-operations), [Discovery harness](guides/DISCOVERY_HARNESS.md) |
| Precision modes | `fp32` (default), `f16_rne_f32_accum`, opt-in `bf16_rne_f32_accum` (`2.42 → 0.76 ms` large Causal Decoder inf), and `tf32x3_f32_accum` (`1.725 → 1.663 ms` Causal Decoder inf), all with FP32 state/accumulation. | [Numerics](reference/MODELS.md#numerics) |
| Kernel inputs & generators | Typed Python `@kernel`/`@device`, CUDA C/C++ (auto-isolated PyTorch `.cu` extensions), and PTX (`KERNELS.md`); `gemm` (`44`-contract table), `rowwise` (`5`-contract table), and `fastmm` research plans. | [Kernels](reference/KERNELS.md) |
| Tests & safety | `5,862` local tests passed; `24/24` zero-TOML Modal A100 cases passed; Compute Sanitizer (`memcheck`/`racecheck`/`synccheck`) passed across `9` projection, `16` decode, and `64` index-reduction workloads. | [A100 repository gate](https://modal.com/apps/qingyang-lucas-fang/main/ap-XVpx9jVsAiARMIFyy3izAh), [Benchmarks](research/BENCHMARKS.md) |
| Open gaps | Original 51-item register plus G52–G59 (large dense GEMM/conv speed vs Inductor/cuDNN, Large ViT step-1 AdamW tolerance `8.65e-5`, BF16 end-to-end tolerance, non-default CUDA-graph replay, unpromoted shortlist matching). | [Known gaps](#known-gaps) |

---

## Verification & test summary

- **Full local test suite:** **`5,862`** tests passed (with the precision-dispatch test passing on rerun after correcting its mode string in the test).
- **Modal A100 zero-TOML gate (`tests/test_arbitrary_repos_modal.py`):** **`24/24`** repository cases passed on A100, including static `einsum`, masked GQA cache-append decode, int64 `argmax`/`argmin` token router, additive `-inf` SDPA masks with gradients, `ConvTranspose1d`/`ConvTranspose2d`, `BatchNorm` running state, BF16 and compensated TF32 training tails, `gather`/`index_select`, and shared/per-row shortlist inference and training.
- **CUDA Compute Sanitizer:** Clean `memcheck`, `racecheck`, and `synccheck` across `9` small projection cases, `16` short-query decode cases, `64` index-reduction workloads, `36` grouped-conv/wide-sum cases, and `32` `argmax` workloads ([`exp/triton_parity/a100_review/README.md`](../exp/triton_parity/a100_review/README.md)).
- **Reproducible 10-repo × 3-scale benchmark (`exp/full_ml_benchmark/`):** `54/60` initial checks passed (`Small` `9/10` inf & `10/10` train, `Standard` `9/10` inf & `10/10` train, `Large` `9/10` inf & `7/10` train); follow-up large inference rerun passed **`10/10`** OA correctness gates. Large ViT AdamW numerical gate (`8.65e-5` max diff) remains open.
- **Assisted discovery (`G55`):** `--discovery-assistant local` recovered **`17/17`** held-out solvable contracts with **`4/4`** negative rejections and `0/21` incorrect proposals (`3.78 ms` warm cache). See [DISCOVERY_HARNESS.md](guides/DISCOVERY_HARNESS.md).

Full campaign tables live in [BENCHMARKS.md](research/BENCHMARKS.md), system architecture in [ARCHITECTURE.md](architecture/ARCHITECTURE.md), and experimental outcomes in [RESEARCH.md](research/RESEARCH.md).

---

## Known gaps

Tracked originally in [compiler_exp/gap_closure/gap-register.json](../compiler_exp/gap_closure/gap-register.json) (`G01`–`G51`) plus acceptance gaps `G52`–`G59`. `"Partial"` indicates a bounded, validated subset—not general capability.

| Gap | Area | State |
|---|---|---|
| G01 | Exact-division verification counterexample | Resolved |
| G02 | Full semantic conformance beyond the scalar contract ledger | Partial |
| G03 | Python types and numerics | Partial (`f16`/`bf16`/8/16-bit storage; no `f16`/`f64` scalar arithmetic) |
| G04 | Reusable Python functions and library calls | Partial (static pure `@device` helpers only) |
| G05 | Python objects, containers, compile-time programming | Partial (`Final` numbers and tuples) |
| G06 | Unrestricted Python control flow | Partial |
| G07 | Tensor/view/layout API for kernel arrays | Partial (checked shaped `Buffer`s) |
| G08 | Python GPU primitive vocabulary | Partial (atomics incl. `f32` add, max/min, full-warp shuffles, barriers, math library) |
| G09 | Memory safety and shared-memory initialization checks | Partial |
| G10 | PTX parameter ABI and module grammar | Partial |
| G11 | Scalar arithmetic/types/modifiers of general CUDA PTX | Partial (`f16`/`f16x2`, sign-copy, rounding/FTZ/SAT `f32`; `f64` open) |
| G12 | Memory widths and vector forms | Partial |
| G13 | Address spaces and module storage | Partial (static local frames, dynamic shared memory; no initialized globals) |
| G14 | Atomics, reductions and memory ordering | Partial (32-bit atomics, bounded scopes) |
| G15 | Warp/block collectives | Partial (full-warp shuffles, votes, `bar.warp.sync`) |
| G16 | Device calls and cross-module linking | Partial (static specialization; no call ABI) |
| G17 | Register/predicate spilling | Partial (bounded `LDL`/`STL` spilling) |
| G18 | Tensor instruction and async-pipeline coverage | Open |
| G19 | Architectures beyond SM80 | Open |
| G20 | Independence from NVIDIA's container/toolchain | Open |
| G21 | Framework operator coverage | Partial (`argmax`/`argmin`, `ConvTranspose1d/2d`, static FP32 `einsum`; `Conv3d`, complex contractions, and dynamic selection ops remain open — [MODELS.md](reference/MODELS.md#supported-operations)) |
| G22 | Dynamic control flow and shapes in models | Open (fixed shapes per plan; meta tracer resolves static `x.size()` / optional kwargs) |
| G23 | Model dtypes and AMP | Partial (`f16_rne_f32_accum`, `bf16_rne_f32_accum`, forward `tf32x3_f32_accum`; autocast and FP16/BF16 activation storage remain open) |
| G24 | Arbitrary strides, aliases and mutation | Partial (`allow_inplace = true` lowers inplace activations and `+=`/`-=`/`*=`/`/=` in SSA form) |
| G25 | Broadcast batched matmul | Resolved for rank 2–4 `matmul` (`bmm` requires equal batches) |
| G26 | Resource bounds excluding large ML shapes | Mostly resolved (up to $2^{28}$ elements per tensor) |
| G27–G28 | Attention features and materialized score matrices | Partial (fused FP32 short-query decode up to 4 query rows & 32K keys without score materialization; longer queries and training keep global score/prob buffers) |
| G29 | General gather/scatter | Partial (dense `torch.gather`, `index_select`, and single-vector bracket indexing with deterministic backward; general scatter, Boolean mask indexing, and multi-index selection open) |
| G30 | Embedding-gradient and reduction scaling | Partial (large dense bag gradients use tiled token-order accumulation; skewed/very-large vocabularies need more tuning) |
| G31 | Loss functions | Partial (MSE and N-D mean cross-entropy with `ignore_index` and `label_smoothing`) |
| G32 | Higher-order / external autograd | Open |
| G33 | RNG, training dropout, mutable buffers | Partial (`BatchNorm1d/2d/3d` running state and checkpointed Philox dropout; general buffer mutation open) |
| G34 | Optimizer families and options | Partial (SGD, Adam, AdamW, LR schedules, `clip_grad_norm`; no parameter groups) |
| G35 | Complete application checkpoints | Partial (owned native program state) |
| G36 | Adaptive/indexed training under CUDA-graph replay | Partial (indexed/CE plans replay; non-default optimizers & ragged bags run direct) |
| G37 | Synchronizing host index validation | Mostly resolved (device-side for embeddings/gather/`index_select`/CE; `EmbeddingBag` validates on host) |
| G38 | Distributed / multi-GPU training | Open |
| G39–G41 | KV decode variants, paged cache, serving | Partial (bounded `DecodeSession` appends via `torch.cat`; in-place append, paged cache, and dynamic serving open) |
| G42 | Real build and dependency graphs | Partial (recorded per-source flags, `compile_commands.json`, hashes) |
| G43 | Custom ops inserted into models | Partial (`@custom_op` / `[[model.custom_ops]]` with Python/CUDA/PTX kernels, methods, multi-output or derived backward) |
| G44 | Host orchestration | Open |
| G45–G46 | General scheduling/cost models & whole-model fusion | Partial (SM80 tiles for dense conv/GEMM/BF16, shortlist projection/SGD fusion, gather/index_select bitmaps, BF16 fused transpose-pack; general graph-wide fusion/cost model open) |
| G47–G48 | Compile and per-kernel profiling attribution | Partial |
| G49 | Full-workload comparisons | Partial (reproducible 10-repo runner; serving and end-to-end comparator sweeps ongoing) |
| G50 | Independent test breadth | Partial (`24` Modal A100 zero-TOML repo cases pass; needs broader third-party projects and CI GPU gating) |
| G51 | Stale rejection and nondeterministic sampling in regressions | Resolved |
| G52 | Memory safety for generated operators | Partial (Compute Sanitizer clean across checked GEMM, BF16, grouped/split-K conv, ragged, shortlist, decode, and index workloads; extend to more layout tails) |
| G53 | Representative input batches for repository compilation | Resolved for fixed shapes via `--example-batch FILE.npz` ([ML_REPO_GUIDE.md](guides/ML_REPO_GUIDE.md#input-data-and-what-training-means-here)) |
| G54 | Reproducible performance acceptance | Partial (`exp/full_ml_benchmark/` runs from `main`; extend automated paired acceptance to serving/transfers) |
| G55 | Assisted discovery for complex repositories | Partial. Offline discovery recovered 17/17 held-out bindings. Hosted ID ranking and reuse of a saved contract passed A100 smoke tests. Cases [08](guides/DISCOVERY_HARNESS.md#discovering-a-fixed-inference-profile), [09](guides/DISCOVERY_HARNESS.md#selecting-an-observed-forward-method) and [10](guides/DISCOVERY_HARNESS.md#discovering-inputs-from-a-fixed-dataset) passed full A100 builds without hints (3/12). The normal forward in [case 10](guides/DISCOVERY_HARNESS.md#full-build-with-3d-spectral-layers) and the primary models in cases [11](guides/DISCOVERY_HARNESS.md#full-build-with-named-example-batches), [16](guides/DISCOVERY_HARNESS.md#full-build-with-static-scans-and-runtime-randomness) and [17](guides/DISCOVERY_HARNESS.md#complex64-inference-with-named-batches) passed full builds with supplied batches. Broader hosted evaluation and dynamic capture remain open. [Discovery evidence](guides/DISCOVERY_HARNESS.md) |
| G56 | Compensated TF32 projection performance and accuracy | Partial (extend accuracy checks past 1,536 K-features, reduce packing/conversion overhead vs FP32/Inductor) |
| G57 | Shared shortlist derivatives and updates | Partial (up to 512 picks without full upstream grad allocation + fused plain SGD; cross-check non-SGD state and close remaining gap to packed Inductor) |
| G58 | Evidence for each supported operator | Partial (`tools/model_operator_evidence.py` maps lowered ops to launch verification; extend inventory across independent repos) |
| G59 | Large MSE reductions | Resolved for native FP32 MSE (`>= 16,384` elements tiled cleanly with bitwise SGD replay parity) |

### What needs to close for SM80 repository use

| Goal | Relevant gaps | Acceptance evidence |
|---|---|---|
| Compile a representative repo with minimal adaptation | G21–G35, G42–G44, G50, G53, G55, G58 | Build and replay unchanged training and inference fixtures. Record source modifications, TOML overrides, observed graph breaks, and unsupported operators. Check actual outputs, gradients, and mutable state across input variants. |
| Validate generated kernels and custom CUDA/PTX | G02–G18, G51–G52 | Cover the admitted op, type, modifier, ABI, and memory forms with independent oracles. Prioritize instructions seen in real repositories and verify from source through CUDA launch. |
| Reach A100 inference and training performance targets | G26–G30, G36–G41, G45–G49, G54, G56–G57, G59 | Compare matching workloads and precision with paired timings, full correctness, kernel ownership, and clear failure attribution, including large/tail shapes, transfers, compile, and warm runtime. |
| Support a new execution platform or toolchain | G19–G20, G38 | Add dedicated device, workload, and correctness gates for any new SM target, standalone ELF generation, or multi-device training. |

## Next priorities

1. **Resolve remaining large-shape correctness gates:** Root-cause Large ViT's `8.65e-5` step-1 AdamW parameter diff and extend Compute Sanitizer tail coverage.
2. **Close large dense GEMM, conv gradient & prefill gaps vs. Inductor/cuBLAS:** Profile large normalization/conv/matmul paths and reduce TF32/BF16 conversion/packing overhead.
3. **Broaden unchanged repository capture:** Expand zero-TOML + assisted discovery across dynamic shapes (`DecodeSession` / multi-profile dispatch), autocast/dtype propagation, `Conv3d`, and advanced indexing.
4. **Device-side `EmbeddingBag` bounds & ragged scaling:** Move remaining host index/offset validation on-device and benchmark skewed/large vocabularies.
5. **Track platform expansion separately (`G19`, `G20`, `G38`):** Gate future SM architectures, standalone ELF emission, and multi-GPU behind dedicated acceptance suites.
