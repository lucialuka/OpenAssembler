# Research synthesis & outcome ledger

OpenAssembler's experimental work separates **correctness**, **backend parity** (same-PTX `ptxas`), **library speed** (`cuBLAS`), and **whole-model parity** (`TorchInductor` / `Triton`). Current supported behavior lives in [STATUS.md](STATUS.md), [MODELS.md](MODELS.md), [KERNELS.md](KERNELS.md), and [ARCHITECTURE.md](ARCHITECTURE.md); when this log and those pages disagree, trust them and the source.

---

## Part 1: Major experimental campaigns

### 1. Whole-model parity vs. PyTorch eager & TorchInductor/Triton

| Campaign | Environment | Outcome | Key takeaway |
|---|---|---|---|
| **Baseline** (`exp/triton_parity` Dec 2) | Modal A100-40GB, CUDA 12.8 | `0.07–0.86×` Inductor (`10/12` pass) | Per-shape admission & host enqueue (`429 µs` forward) dominated runtime |
| **Modal Final** (`exp/triton_parity` Dec 2) | Modal A100-40GB, CUDA 12.8 | **`19/20` wins** (`2.14–4.99×`, `causal_decoder-std` infer `0.95×`); `ragged_recommender` unsupported | Shape-general kernels + per-phase CUDA graphs + `_fast_forward` (`429 → 52 µs`) |
| **Colab Stage 3** (`compiler_exp/a100_colab_20261206` Dec 7) | Colab A100-40GB (SSH), CUDA 13.0, PyTorch 2.14, Triton 3.8 | **`12/12` pass, `23/24` wins (`1.20–4.79×`)**; `causal_decoder-std` infer **`1.49×`** (`349 vs 518 µs`) | Dynamic `tokens` `EmbeddingBag` unlocked `ragged_recommender`; FP32 `tiled_gemm` reg cut (`130 → 126`, `-19.3%`) beat Inductor on `causal_decoder-std` |
| **Unpromoted `ragged_scatter`** (`compiler_exp/ragged_scatter` Dec 2) | Modal A100-40GB | `4.02–4.04×` on `ragged_recommender-std` (`11.290 → 2.808 ms`) | `atom.global.cas.b32` scatter backward removes the `0.37×` deterministic scan bottleneck (`8566 vs 3212 µs`), awaiting promotion |

### 2. Single-kernel GEMM/rowwise audit & NCU attribution

- **GEMM policy dispatch (`exp/dispatch_tuning`, `compiler_exp/latency_hiding`):** `44` exact FP16/BF16 RCR GEMM contracts (`36` tuned policies at `1.03–2.46×` over OA's baseline, `8` baseline retentions). Across the `42` forward and `34` baseline backward contracts audited in `exp/report/REPORT.md`, OA remains slower than same-PTX `ptxas` in `42/42` forward (`1.148×` geomean slower) and `34/34` backward (`1.299×` geomean slower), while beating `cuBLAS` on `6/42` forward and `3/34` backward shapes.
- **NCU root-cause (`exp/a100_counters`, `compiler_exp/a100_colab_20261206`):** On `16384×4096×4096` FP16 (`morton8`), OA (`2,848 µs`, `216` regs) and `ptxas` (`2,669 µs`, `236` regs) execute identical tensor math (`134.22M` `HMMA` ops), while OA issues ~`32%` more non-tensor instructions (`287.6M` vs `218.0M` total) and spends `50.56%` vs `37.70%` in wait stalls. `morton8` cuts `ptxas` DRAM traffic `4.54 → 1.29 GB` (OA `3.08 → 1.08 GB`) and lifts L2 hit rate (`63.6 → 84.9%` OA).
- **Rowwise (`exp/dispatch_tuning`):** Out of `58` FP32 softmax/LayerNorm contracts, `5` promoted non-4-warp CTA plans (`1.089–1.874×` over `ptxas` in `exp/report`; `1.03–1.13×` over OA's 4-warp baseline).

### 3. Strict 3-task FP16 diagnostic audit & negative findings

- **116-stage 3-task audit (`exp/report`, `exp/nn_round2`):** Paired against fixed `64×64×32` Triton tiles on MLP, decoder prefill, and classifier, OA passed `368/368` isolated local checks (`rtol=0.002`) yet failed `6/6` strict whole-trajectory gates (`0/6`) due to FP16 midpoint requantization across 6 packed boundaries. Triton ran `1.016–1.255×` faster steady-state, whereas OA avoided Triton's `3.8–6.5 s` cold JIT compile (`1.1–4.3 ms` cold compile+run).
- **BF16 Inductor training gate (`exp/weaknesses`):** Both eager-policy BF16 Inductor training and `emulate_precision_casts` failed the unchanged parameter gate (`blocks.{0,1}.qkv.bias` `max_abs=0.00718`).

### 4. Correctness, formal proofs & zero-TOML coverage

- **Formal arithmetic proofs:** `opt/divconst.py` proved `66/66` 32-bit constant div/rem lowerings via Z3 and exhaustive $2^{32}$ C execution (`corpus/sm_80/divconst_proofs.json`).
- **Semantic & coverage gates:** `compiler_exp/semantic_acceptance` lifted `add.sat.s32`/`sub.sat.s32`/`setp.eq.ftz.f32` to `24/24`; `closed_exp/coverage.json` (`compiler_exp/coverage_matrix`) verified `27/39` matrix cases (`12` intentional scope/contract rejections); `compiler_exp/cuda_ragged_backward` recovered `ATOMG.E.ADD.F32` and `I2F.{S64,U64}`; `compiler_exp/repo_adaptation` + Colab Phase B verified `6/6` zero-TOML repositories (`0` vendor/ptxas fallback).

### 5. Assisted discovery harness & local ML/RL policy (Gap G55)

Evaluated OpenAssembler's 3-gate compiler-grounded discovery harness (`discovery_context.py`, `discovery_policy.py`, `discovery_harness.py`) across a held-out 21-repository corpus (`17` solvable: `5` real `testcases/01..05` without `openassembler.toml` + `12` complex custom repos; `4` negative/ambiguous/security Group C repos) and audited all 10 `testcases/01`–`10` repositories in [DISCOVERY_HARNESS.md](DISCOVERY_HARNESS.md) and [compiler_exp/discovery_harness/README.md](../compiler_exp/discovery_harness/README.md).

- **Method 1 local ML/RL policy training (`train_policy.py` → `discovery_policy.json`, `training-report.json`):** Trained in pure stdlib Python (`3.68 s`) on a strictly disjoint 54-repository synthetic dataset (`38` train: `29` solvable + `9` negative; `16` validation: `13` solvable + `3` negative) using L2-regularized asymmetric logistic loss plus contextual-bandit REINFORCE policy gradient over `20` interpretable AST/config features (`R = +1.0` exact verified recovery, `-2.0` incorrect proposal, `+0.5` correct negative abstention, `0.0` conservative abstention; calibrated `abstention_threshold = 0.62`, `margin_threshold = 0.12`). Achieved **29/29 (100.0%)** train and **13/13 (100.0%)** validation recovery, **0.0%** incorrect proposals, and **100.0%** negative abstention (mean reward `0.8816` train / `0.9062` validation).
- **Held-out 21-repo 5-configuration ablation (`eval-results.json`):**

| Configuration | Evidence scope | Solvable rec | Full contract | Custom-op P/R | Incorrect | Group C | Repair lift | Median / P95 ms | API |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_baseline` | Real static AST + CPU FX | 1/17 (5.9%) | 1/17 (5.9%) | 0% / 0% | 0/21 (0.0%) | 4/4 | 0.0% | 2.5 / 14.6 | 0 |
| `raw_nemotron_legacy` | Simulated LLM (6 KB / 7-field / no FX) | 5/17 (29.4%) | 1/17 (5.9%) | 0% / 0% | 12/21 (57.1%) | 1/4 | 0.0% | 0.35 / 1.17\* | 20 |
| `local_ml_cegis` (Method 1) | **Real offline ML + real CPU FX** | **15/17 (88.2%)** | **15/17 (88.2%)** | 100% / 66.7% | **0/21 (0.0%)** | **4/4** | 0.0% | 2068.0 / 3011.4 (cache: 3.78) | **0** |
| `nemotron_harness_cegis` (Method 2) | Simulated LLM + real CPU FX CEGIS | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4** | **+41.2% (7/17)** | 2297.3 / 6028.9\* | 27 |
| `hybrid_local_plus_nemotron` | Real offline ML + simulated LLM + real CPU FX | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4** | +5.9% (1/17) | 2126.9 / 3434.6\* | **10 (-63%)** |

- **Security & cache measurements:** Security Gate 1 blocked **4/4 (100.0%)** injection/traversal probes (`build_backend="ssh"`, `host`, `../etc/passwd`, `../../escape.cu`). Warm discovery cache hits on `local_ml_cegis` took **`3.78 ms`** median (`547×` faster than cold isolated subprocess preflight, whose `verify_ms` averaged `1,571.8 ms` vs. `2.66 ms` AST context and `0.15 ms` policy scoring).
- **Evidence boundaries:** `deterministic_baseline` and `local_ml_cegis` ran real offline local execution plus real local CPU PyTorch FX preflight (two `.cu` custom-op repos verified via CPU eager forward + static `.cu` `__global__` symbol checks on macOS without `nvcc`; the Python `@kernel` custom-op repo compiled through `pyfront` and passed full CPU FX preflight). `raw_nemotron_legacy`, `nemotron_harness_cegis`, and the escalation path of `hybrid_local_plus_nemotron` were measured under a paired deterministic simulated LLM fault/truncation/injection profile (`*` excludes network RTT); live NVIDIA Nemotron API evaluation (`evaluate.py --live-nemotron` with `NVIDIA_API_KEY`) and end-to-end A100 compile/replay across all 17 held-out repos remain open. Discovery runs strictly before CPU FX capture with zero backend/runtime hot-path changes.

---

## Part 2: Complete 82-idea outcome ledger

The per-idea dossiers were folded into this table in December 2026; the full original text is in Git history (`git log -- docs/research/ideas`).

| Outcome | Ideas |
|---|---:|
| Implemented | 40 |
| Validated, not integrated | 9 |
| Tested, not selected | 22 |
| Untested or hardware unavailable | 11 |

## Implemented

Used by the current compiler or available as an explicit option, under the stated contract.

| Idea | Finding | Evidence |
|---|---|---|
| <a id="tensor-address-generation"></a>Carry-linked pointer updates and folded shared addresses | The earlier address work reduced one selected kernel from 1,898 to 1,812 static non-NOP instructions; six same-worker cases improved about 0.9–5.4%. | [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/backend](../openassembler/backend), [openassembler/kernels](../openassembler/kernels) |
| <a id="state-verification-diagnostics"></a>Complete application-state verification diagnostics | Checks all state groups under unchanged gates and bounded failure reports; exposes both BF16 parameter failures (historical `torchfront` archive + whole-stack checks). | [openassembler/torchfront](../openassembler/torchfront), [exp/weaknesses](../exp/weaknesses), [exp/whole_stack](../exp/whole_stack) |
| <a id="constant-division"></a>Constant integer division and remainder lowering | The implemented 32-bit lowering removes a reciprocal-based path from direct PTX division/remainder sites. | [openassembler/opt](../openassembler/opt), [examples/div_by_const.ptx](../examples/div_by_const.ptx) |
| <a id="cooperative-softmax"></a>Cooperative FP32 row softmax | Warp-per-row FP32 softmax has measured exact CTA geometry; earlier serial-mapping gains and current W4-relative geometry gains are separate, with no whole-model claim. | [openassembler/kernels](../openassembler/kernels), [openassembler/rowwise.py](../openassembler/rowwise.py), [openassembler/runner.py](../openassembler/runner.py) |
| <a id="cooperative-layernorm"></a>Cooperative population LayerNorm | Shifted warp-per-row population LayerNorm has measured exact CTA geometry; affine parameters, saved statistics and backward remain outside the production operator. | [openassembler/kernels](../openassembler/kernels), [openassembler/rowwise.py](../openassembler/rowwise.py), [exp/weaknesses](../exp/weaknesses) |
| <a id="cuda-cpp-frontend"></a>CUDA C/C++ frontend through nvcc PTX | nvcc supplies CUDA parsing/PTX, while OpenAssembler supplies supported native SASS generation. | [openassembler/cppfront.py](../openassembler/cppfront.py), [openassembler/frontend.py](../openassembler/frontend.py), [openassembler/build.py](../openassembler/build.py) |
| <a id="grouped-n-cta-swizzle"></a>CUTLASS-style grouped-N CTA traversal | Explicit grouped_n8 traversal and checked launch mapping are integrated; no grouped-N policy won the Nov 11 42-contract frozen replay (44 entries now in `sm80_gemm_dispatch.json`), while older tall gains remain scoped evidence. | [exp/gemm_dispatch](../exp/gemm_dispatch), [exp/dispatch_tuning](../exp/dispatch_tuning) |
| <a id="cutlass-load-next-compute-current"></a>CUTLASS-style load-next / compute-current fragment schedule | Explicit load-next is admitted for two exact FP16/BF16 shapes; no load-next policy won the Nov 11 42-contract frozen replay, while earlier gains remain valid against their recorded controls. | [exp/tensor_scheduler](../exp/tensor_scheduler), [exp/dispatch_tuning](../exp/dispatch_tuning) |
| <a id="dead-code-and-copy-elimination"></a>Dead-code removal, copy coalescing and local folding | These passes are in the regular scalar and tensor compilation pipelines before allocation. | [openassembler/backend](../openassembler/backend), [openassembler/build.py](../openassembler/build.py) |
| <a id="direct-pointer-homes"></a>Direct pointer homes for asynchronous GEMM copies | Direct homes remove redundant pointer copies; exact current dispatch selects direct/early combinations while tall regressions retain other policies. | [openassembler/backend](../openassembler/backend), [openassembler/kernels](../openassembler/kernels), [openassembler/gemm.py](../openassembler/gemm.py) |
| <a id="early-gemm-pointer-advance"></a>Earlier pointer advancement in tensor mainloops | Explicit pointer-advance late/early/auto rules coexist with exact measured dispatch; current complete plans select 25 early policies while tall contracts keep legacy/late Morton. | [exp/dispatch_tuning](../exp/dispatch_tuning), [exp/nn_round2](../exp/nn_round2) |
| <a id="low-rank-factorization-library"></a>Exact AlphaTensor/Strassen factors and FP32 research plans | Exact factors and explicit FP32 research plans exist; sampled/interrupted timing records do not prove a general win. | [openassembler/fastmm](../openassembler/fastmm) |
| <a id="runtime-integer-indexing"></a>Exact runtime integer indexing and F2I source collection | F2I source-register WAR protection repairs the large-grid runtime remainder failure; independent A100 replays and exact binary continuity are retained. | [exp/native_indexing](../exp/native_indexing), [openassembler/backend](../openassembler/backend) |
| <a id="loop-unrolling"></a>Four-way counted-loop unrolling | The `opt` scalar path applies four-way unrolling to the supported counted-loop form. | [openassembler/backend](../openassembler/backend) |
| <a id="fused-adam-like-update"></a>Fused Adam-like scalar update example | Fused example passes tolerance and beats the chosen eager expression; it is not complete AdamW or a tuned-optimizer comparison. | [examples/nn_ops.py](../examples/nn_ops.py), [exp/whole_stack](../exp/whole_stack), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json) |
| <a id="fused-gemm-epilogues"></a>Fused FP32 bias, residual and ReLU epilogues | The explicit `bias_residual` and `bias_residual_relu` plans compute `(A@B.T + Bias) + Residual`, then optional finite-value ReLU, with FP32 inputs to the epilogue and FP32 output. | [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/kernels](../openassembler/kernels), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="gpu-execution-and-launch-specs"></a>GPU execution, explicit launch specifications and fault isolation | Typed launch planning and fault-isolated local/Modal/SSH transports implemented; both Modal and real Colab A100 SSH execution (Dec 6–7, 2026) are validated. | [exp/attention_half](../exp/attention_half), [Colab A100 results](../exp/triton_parity/RESULTS.md#genuine-a100-40gb--cuda-130-stage3-2026-12-07), [openassembler/runner.py](../openassembler/runner.py), [openassembler/gpu](../openassembler/gpu) |
| <a id="cubin-metadata-splicing"></a>Loadable cubins and metadata-safe code replacement | The production container code parses/serializes CUDA ELF and .nv.info records, replaces kernel text, fixes exit offsets and declares the generated register count. | [openassembler/container](../openassembler/container) |
| <a id="scalar-scheduling"></a>Measured scalar instruction scheduling | Corrected fixed-pipe probes found four cycles for tested same-pipe ALU/FMA pairs, five across tested classes, and 13 from a predicate definition to tested guarded instructions/branches. | [openassembler/backend](../openassembler/backend), [docs/evidence/a100-latency](../docs/evidence/a100-latency) |
| <a id="morton-cta-order"></a>Morton8 logical CTA traversal | Corrected 8×8 CTA traversal is automatically selected for the two independently validated 16384×4096×4096 contracts; it is not an MMA storage layout. | [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/kernels](../openassembler/kernels), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="ptx-native-frontend"></a>Native PTX input and compilation boundary | Supported SM80 PTX routes to the native scalar/tensor backends with explicit verification limits. | [openassembler/backend](../openassembler/backend), [openassembler/ptx](../openassembler/ptx), [openassembler/build.py](../openassembler/build.py) |
| <a id="native-model-bridge"></a>Native Python model graphs, autodiff and launch plans | Bounded OA graphs add FP32 sigmoid/static reductions, batch broadcasting and exact indexed/state contracts; full-state A100/CLI gates and optional repeated per-kernel profiling retain precise evidence. | [compiler_exp/ragged_embedding](../compiler_exp/ragged_embedding), [exp/native_models](../exp/native_models), [examples/native_model](../examples/native_model) |
| <a id="native-relu"></a>Native scalar ReLU example | Finite-input exact example passes; measured large-size PyTorch is faster, with no universal speedup. | [examples/nn_ops.py](../examples/nn_ops.py), [exp/whole_stack](../exp/whole_stack), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json) |
| <a id="native-tensor-gemm"></a>Native SM80 tensor GEMM compiler and mainloop | Contiguous FP16/BF16-to-FP32 GEMM has checked 128×128 and 64×64 CTA families, protected tensor dependencies and 42 exact measured dispatch entries; this is not a complete native transformer compiler. | [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/kernels](../openassembler/kernels), [openassembler/backend](../openassembler/backend) |
| <a id="native-gelu"></a>Native tanh-approximation GELU example | Tanh-GELU passes a predeclared FP64 tolerance, while the old exact gate failure remains and gains depend on size. | [examples/nn_ops.py](../examples/nn_ops.py), [exp/whole_stack](../exp/whole_stack), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json) |
| <a id="operand-reuse-hints"></a>Operand reuse hints and ordering | The tensor scheduler emits reuse hints for supported neighboring HMMA operands. | [openassembler/backend](../openassembler/backend), [openassembler/isa](../openassembler/isa), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="paired-fragment-loads"></a>Paired B-fragment LDSM loads and register-group use | The selected native kernel uses paired `LDSM.x4` B loads. | [openassembler/kernels](../openassembler/kernels), [openassembler/backend](../openassembler/backend), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="arithmetic-instruction-selection"></a>Recovered arithmetic instruction sequences and rounding policy | The standard backend imports retained CUDA 12.8 arithmetic fragments and generates its own words. | [openassembler/backend](../openassembler/backend), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json) |
| <a id="scalar-register-allocation"></a>Register allocation, aligned groups and guarded definitions | The scalar compiler uses virtual values, liveness, stable homes for repeated/guarded definitions and aligned register-group allocation. | [exp/model_perf](../exp/model_perf), [openassembler/backend](../openassembler/backend) |
| <a id="repository-builds"></a>Repository discovery, manifests and safe artifact publication | Static inspect/JSON coverage, source-path shorthand, local build failure reports, safe discovery, manifests, locking and publication. | [openassembler/frontend.py](../openassembler/frontend.py), [openassembler/project.py](../openassembler/project.py), [openassembler/build.py](../openassembler/build.py) |
| <a id="sass-emulator-and-tensor-numerics"></a>SASS execution emulator and fitted tensor arithmetic | Functional execution and fitted tensor arithmetic match A100 hardware across the recorded normal (1,024/1,024) and special-value (104/104) cases; they do not prove real timing. | [openassembler/emu](../openassembler/emu), [SM80_NOTES.md](SM80_NOTES.md#tensor-cores-hmma) |
| <a id="scalar-dependency-correctness"></a>Scalar register dependencies, scoreboards and synchronized shuffles | Fresh binding, reader sets, scoreboard-generation retirement, source WAR and actual WARPSYNC repair hardware failures. | [openassembler/backend](../openassembler/backend), [exp/weaknesses](../exp/weaknesses) |
| <a id="shape-aware-rowwise-dispatch"></a>Shape-aware CTA geometry for rowwise kernels | Five exact FP32 A100 rowwise contracts select heldout-validated CTA warp counts; unknown or stale contracts retain the four-warp plan. | [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/kernels](../openassembler/kernels), [openassembler/rowwise_dispatch.py](../openassembler/rowwise_dispatch.py) |
| <a id="shape-aware-native-gemm-dispatch"></a>Shape-aware native GEMM dispatch and on-device tuning | The original 42-contract replay plus two independently admitted FP16 contracts install 36 tuned native policies and eight baseline retentions; exact identity gates preserve conditional choices. | [exp/dispatch_tuning](../exp/dispatch_tuning), [exp/instruction_overhead](../exp/instruction_overhead), [openassembler/gemm_dispatch.py](../openassembler/gemm_dispatch.py) |
| <a id="shared-layout-swizzling"></a>Shared-memory swizzling and bank conflicts | The selected GEMM uses the tested symmetric 7/7 XOR swizzle. | [openassembler/kernels](../openassembler/kernels), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="sass-encoding"></a>SM80 SASS instruction encoding | The production encoder emits the supported SM80 instructions from generated templates and field maps. | [openassembler/isa](../openassembler/isa) |
| <a id="small-grid-tensor-cta-tiles"></a>Smaller tensor CTA tiles for short transformer GEMMs | Twenty-two exact current contracts select checked tile64 variants after independent replay; shape regressions and same-source ptxas gaps remain. | [exp/shape_coverage](../exp/shape_coverage), [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/kernels](../openassembler/kernels) |
| <a id="stage-pair-specialization"></a>Two-tile stage-pair specialization and peeled drain | All 42 installed GEMM plans retain the explicit two-stage stagepair protocol; combined remains an admissible comparison but wins no frozen row. | [exp/dispatch_tuning](../exp/dispatch_tuning), [openassembler/kernels](../openassembler/kernels), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="python-kernel-frontend"></a>Typed Python kernel frontend | Typed numeric Python and same-file scalar helpers support structured control flow with terminal returns, definite initialization and explicit type/effect/recursion limits. | [openassembler/pyfront](../openassembler/pyfront), [docs/evidence/integration-20261104.json](../docs/evidence/integration-20261104.json), [compiler_exp/gap_closure](../compiler_exp/gap_closure) |
| <a id="vectorized-fp32-epilogue"></a>Vectorized FP32 result stores | The native GEMM epilogue groups FP32 stores into pairs and passes an existing aligned register pair directly when possible. | [openassembler/kernels](../openassembler/kernels), [openassembler/backend](../openassembler/backend), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |

## Validated, not integrated

Correct under its contract, but not deployed as a production path.

| Idea | Finding | Evidence |
|---|---|---|
| <a id="tensor-timing-and-synchronization"></a>Clocked tensor probes and synchronization sweeps | Corrected exact-SASS probes measured an approximately eight-cycle-per-operation slope for the tested dependent HMMA sequence and about 41 cycles per iteration for LDSM→LOP3→IADD3. | [exp/tensor_scheduler](../exp/tensor_scheduler), [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/backend](../openassembler/backend) |
| <a id="cublas-observation-and-baselines"></a>cuBLAS dispatch observation and cuBLASLt controls | Vendor dispatch and matched controls guide independent kernels; no vendor kernel was extracted into the compiler. | [exp/a100_counters](../exp/a100_counters), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="a100-tensor-dependency-scheduler"></a>Four-edge A100 tensor dependency scheduler | A100 probes validate bounded dependency measurements; the generalized four-edge scheduler remains experimental, with no reordered stream promoted. | [exp/dispatch_tuning](../exp/dispatch_tuning), [exp/tensor_scheduler](../exp/tensor_scheduler), [exp/shape_coverage](../exp/shape_coverage) |
| <a id="fused-backward-reductions"></a>Fused local dot products for backward row reductions | Explicit FMA improves selected native backward reductions; smaller cases can lose and same-source ptxas remains faster. | [exp/nn_round2](../exp/nn_round2), [exp/weaknesses](../exp/weaknesses) |
| <a id="tensor-counter-profiling"></a>Hardware-counter-guided tensor analysis | Retained matched profiles show equal tensor work but different overhead and stalls. | [exp/a100_counters](../exp/a100_counters), [docs/evidence/a100-mma](../docs/evidence/a100-mma), [exp/nn_round2](../exp/nn_round2) |
| <a id="nn-arithmetic-campaign"></a>Native NN arithmetic and composed-network campaign | 26 operator families and six custom NN configurations expose conditional gains and failed training gates; no general CUDA superiority. | [exp/nn_round2](../exp/nn_round2) |
| <a id="stable-gelu-backward"></a>Stable analytic GELU backward | A stable exponential derivative passes the unchanged accuracy gate after the direct-tanh form fails; no ptxas speed win. | [exp/nn_round2](../exp/nn_round2) |
| <a id="sparse-mma-capability"></a>Structured-sparse MMA capability probes | Limited ptxas-built sparse probes ran on A100; native OA sparse code generation and speedup are not established. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/backend](../openassembler/backend) |
| <a id="whole-transformer-evaluation"></a>Whole-transformer training and inference evaluation | Nine of ten configurations pass both rounds; gains use Inductor/Triton and BF16 training remains excluded. | [exp/whole_stack](../exp/whole_stack), [exp/dispatch_tuning](../exp/dispatch_tuning) |

## Tested, not selected

Tried and rejected: failed a gate, lost on speed, or added nothing distinct. Not proof the idea is impossible.

| Idea | Finding | Evidence |
|---|---|---|
| <a id="adam-epsilon-sensitivity"></a>Adam epsilon sensitivity of near-invariant BF16 key bias | Changing epsilon explains sensitivity under a different training policy; it is not a repair of the original gate. | [exp/whole_stack](../exp/whole_stack) |
| <a id="asymmetric-shared-banking"></a>Asymmetric shared-memory address layouts | The historical shared-layout sweep tested asymmetric 7/3 and 3/7 swizzles against symmetric 7/7. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/kernels](../openassembler/kernels) |
| <a id="compile-time-low-rank-mma"></a>Compile-time rank-seven versus rank-eight native MMA | Compile-time rank-seven tests did not establish a competitive precision-matched end-to-end tensor mainloop. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/fastmm](../openassembler/fastmm) |
| <a id="prefetch-and-fragment-windows"></a>Copy prefetch hints and bounded fragment windows | The production follow-up tested cp.async L2-prefetch modifiers, B-fragment windows of two/four and bounded prefetch. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/kernels](../openassembler/kernels) |
| <a id="deeper-pipelines-and-tile-shapes"></a>Deeper copy pipelines and larger tiles | For the tested 64-wide K tile, two stages beat three/four: approximately 1.003 ms versus 1.178/1.180 ms in the archived run. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="hilbert-and-grouped-cta-order"></a>Hilbert, grouped-M and alternative CTA orders | The phase-five study tested N-fast, grouped-M, Morton8 and Hilbert8 while retaining the physical HMMA/LDSM/LDGSTS words and controls. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="inference-weight-packing-cache"></a>Immutable inference weight-packing cache | Versioned eager packing and immutable captured inference pass 26 method/network pairs; equally cached ptxas remains faster. | [exp/nn_round2](../exp/nn_round2) |
| <a id="joint-tensor-options"></a>Joint direct-pointer, traversal and epilogue options | Joint combinations pass full correctness; direct-plus-fusion has narrow gains while direct-plus-Morton is mostly neutral or worse. | [exp/nn_round2](../exp/nn_round2) |
| <a id="scalar-attention-score-baseline"></a>Naive scalar attention-score baseline | The illustrative score kernel fails its retained exact gate; it is not a fused attention implementation. | [examples/nn_ops.py](../examples/nn_ops.py), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json) |
| <a id="scalar-matmul-baseline"></a>Naive scalar matrix-multiplication baseline | The scalar example fails its retained exact gate and is not the validated tensor-core GEMM. | [examples/nn_ops.py](../examples/nn_ops.py), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json), [openassembler/kernels](../openassembler/kernels) |
| <a id="native-hybrid-mlp"></a>Native GEMMs inside a complete hybrid residual MLP | Complete hybrid steps are checked, including packing and optimizer work; effects are mixed and integration is experimental. | [exp/whole_stack](../exp/whole_stack), [exp/weaknesses](../exp/weaknesses) |
| <a id="non-tensor-address-overhead"></a>No-op address instruction removal | Removing eight proven no-op address adds passed full output checks and reduced static SASS, but did not improve paired A100 timing. | — |
| <a id="padded-training-hook"></a>Padded forward/backward integration prototype | The phase-two FP16/BF16 hook passed forward/backward and three-step state checks under its explicit padding/rounding policy. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="l2-persistence"></a>Persisting-L2 cache allocation policies | The controlled cache-policy study performed 224 output checks across square/tall FP16/BF16 and policy settings, with graph-node policy readback. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="post-allocation-pointer-forwarding"></a>Post-allocation pointer-copy forwarding | The tested rewrite is correct but produces exactly the direct-pointer stream; it adds no distinct optimization. | [exp/weaknesses](../exp/weaknesses), [openassembler/backend](../openassembler/backend) |
| <a id="bf16-cast-preservation"></a>Preserving intermediate casts as a BF16 repair attempt | Keeping eager-like casts still fails the original BF16 parameter gate; the setting was not promoted. | [exp/weaknesses](../exp/weaknesses), [openassembler/torchfront](../openassembler/torchfront) |
| <a id="pytorch-application-capture"></a>PyTorch application capture and saved replay | Historical verified Inductor/Triton capture/replay, now disabled and superseded by the OA-native model bridge; retained results are not OA codegen gains. | [openassembler/torchfront](../openassembler/torchfront), [exp/whole_stack](../exp/whole_stack) |
| <a id="runtime-factor-low-rank-triton"></a>Runtime-factor Triton low-rank lowering | The early A10040GB prototype was far slower: at 4096³ FP16, cuBLAS was about 0.511 ms, direct Triton 1.325 ms, Strassen 11.611 ms and AlphaTensor 13.041 ms. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="scalar-cross-entropy-baseline"></a>Serial scalar cross-entropy baseline | The example exists, but its retained exact hardware gate fails; no speedup is admitted. | [examples/nn_ops.py](../examples/nn_ops.py), [docs/evidence/nn-study-a100-20261102.json](../docs/evidence/nn-study-a100-20261102.json) |
| <a id="software-register-caching"></a>Software fragment caching in registers | Bounded B-fragment windows of two/four and prefetch variants passed correctness but were slower across seven paired rounds on the tested workloads. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/backend](../openassembler/backend) |
| <a id="producer-consumer-warps"></a>Software producer/consumer warp specialization | The tested role-split variants passed four large-case A100 correctness checks but measured about 1.019–1.943 ms and lost to the unified-warp schedule. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="mbarrier-overlap"></a>Two-slot asynchronous barrier overlap | A two-slot one-CTA overlap probe works; dense-GEMM integration and an application benefit remain unproven. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |

## Untested or hardware unavailable

Proposals, partial implementations, or features the A100 does not have.

| Idea | Finding | Evidence |
|---|---|---|
| <a id="a100-hardware-limits"></a>A100 feasibility: TMA, clusters, FP8, DPX and virtual grouping | Missing hardware capabilities cannot be enabled by a compiler flag; software substitutes remain distinct proposals. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/kernels](../openassembler/kernels) |
| <a id="adaptive-shared-memory-budgeting"></a>Adaptive shared-memory budgeting | Two fixed 32/64 KiB GEMM families are shape-selected; independent adaptive stage/operand/epilogue budgeting remains unimplemented. | [openassembler/kernels](../openassembler/kernels), [openassembler/gpu](../openassembler/gpu), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="multi-precision-accumulation"></a>Alternative multi-precision accumulation paths | The implemented tensor GEMM already uses mixed precision in the ordinary sense: FP16/BF16 inputs with FP32 accumulation and FP32 output. | [openassembler/kernels](../openassembler/kernels), [openassembler/emu](../openassembler/emu) |
| <a id="automatic-sass-sequence-search"></a>Automatic equivalent SASS sequence search | Historical candidate searches explored several epilogue orders, fragment windows, pre-addressing, operand orders and scheduler variants; selected changes contributed to the current GEMM. | [docs/evidence/a100-mma](../docs/evidence/a100-mma), [openassembler/backend](../openassembler/backend) |
| <a id="control-flow-lifting"></a>Control-flow recovery and a SASS-to-PTX lifter | Useful instruction and reconvergence patterns were observed; a complete structured lifter is not shipped. | [openassembler/emu](../openassembler/emu), [openassembler/ptx](../openassembler/ptx) |
| <a id="architecture-portability"></a>Cross-architecture encoding and cubin observations | Historical CUDA 12.8 probes examined common control fields on SM75/86/90/100/120 and parameter/ELF metadata changes. | [openassembler/build.py](../openassembler/build.py), [openassembler/container](../openassembler/container), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="cuda-l2-source-audit"></a>CUDA-L2 project source audit | Pinned public source and contracts were inspected; a faithful port and performance reproduction remain open. | [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="low-rank-transform-fusion"></a>Fuse low-rank transforms into operand staging | The existing runtime-factor and tiny compile-time studies identify this as promising future work. | [openassembler/fastmm](../openassembler/fastmm), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="joint-layout-register-search"></a>Joint shared-layout and register-fragment search | Existing swizzle experiments largely held register organization fixed; fragment-window and tile experiments explored other dimensions separately. | [openassembler/kernels](../openassembler/kernels), [openassembler/backend](../openassembler/backend), [docs/evidence/a100-mma](../docs/evidence/a100-mma) |
| <a id="cutlass-cublas-public-techniques"></a>Public CUTLASS and cuBLASLt techniques for A100 | Tile, traversal, load-next and exact dispatch have separate implemented dossiers; generalized pipeline, staged-epilogue, split-K and joint cost-model transfers remain proposals. | [exp/dispatch_tuning](../exp/dispatch_tuning), [exp/gemm_dispatch](../exp/gemm_dispatch) |
| <a id="compiler-language-and-host-latency"></a>Python versus a compiled host implementation | No profile shows that rewriting the host compiler improves GPU instruction speed; profile individual host passes first. | [openassembler/build.py](../openassembler/build.py), [openassembler/backend](../openassembler/backend), [openassembler/project.py](../openassembler/project.py) |

## References

### GPU instruction sets, tools and APIs

- NVIDIA, [Ampere GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html).
- NVIDIA, [CUDA C++ Programming Guide: L2 Cache Control](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#l2-cache-set-aside-for-persisting-accesses).
- NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), including `cp.async`, `mbarrier`, `mma.sync`, and memory consistency.
- NVIDIA, [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/index.html), including cuBLASLt matmul epilogues and heuristic selection.
- NVIDIA, [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).
- NVIDIA, CUDA 12.8 `ptxas`, `nvdisasm`, `cuobjdump`, CUDA Driver API and installed headers. Versions used in each raw record are retained in its provenance.

### Reverse engineering and compiler systems

- CuAssembler, [source repository](https://github.com/cloudcores/CuAssembler), for public Volta-era SASS assembly/control-field work.
- NVIDIA, [CUTLASS efficient GEMM documentation](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html), for producer/consumer pipelines, shared layouts and epilogue structure.
- NVIDIA, [CUTLASS source](https://github.com/NVIDIA/cutlass).
- Mesa NAK, [source repository](https://gitlab.freedesktop.org/mesa/mesa), used as comparative public ISA implementation material, not as an NVIDIA specification.
- NVBit, [source repository](https://github.com/NVlabs/NVBit), for binary instrumentation background.
- NVLift, binary-to-PTX lifting background (see [lifting research](#control-flow-lifting) for OA's bounded status).

### Matrix multiplication algorithms and graph compilers

- PyTorch, [pinned v2.7.1 Inductor configuration](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/_inductor/config.py), for the documented `emulate_precision_casts` behavior. The A100 cast-preservation experiment in the remediation report failed the unchanged BF16 parameter gate; the option was not promoted.

- Fawzi et al., [Discovering faster matrix multiplication algorithms with reinforcement learning](https://www.nature.com/articles/s41586-022-05172-4), Nature (2022).
- DeepMind, [AlphaTensor code and factorization data](https://github.com/google-deepmind/alphatensor).
- Microsoft, [SubCuber source](https://github.com/microsoft/subcuber), inspected at commit `c7b6fd8c72db4fc83982b26ea6e80e47567d674f`.
- Microsoft, [Mirage source](https://github.com/microsoft/mirage), for graph-level kernel synthesis and persistent-kernel context.
- NVIDIA, [FlashAttention-2 paper](https://arxiv.org/abs/2307.08691), for whole attention partition and data-movement context.

### Important comparison boundary

Public papers, source snapshots and hardware manuals describe possible
techniques. They are not OpenAssembler performance results. The A100 ledger
labels each source-inspection conclusion separately from a correctness-checked
and timed OpenAssembler experiment. Hopper-only TMA and thread-block clusters,
Blackwell-era features, FP8 acceleration on later devices, and DPX are not
available as A100 optimization paths.
