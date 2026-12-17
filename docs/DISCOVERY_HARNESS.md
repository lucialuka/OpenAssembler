# Live Compilation Stages & Assisted Model Discovery Harness

> [!NOTE]
> Assisted discovery and stage tracking operate strictly in the client/frontend layer before CPU FX capture. They never execute arbitrary repository code during static analysis, never import `exp/` or `compiler_exp/`, remain 100% Python stdlib-only in `openassembler/`, and have **zero impact** on compiled SM80 SASS, cubins, `plan.json`, or CUDA runtime hot paths.

When compiling an arbitrary PyTorch repository without an `openassembler.toml`, two distinct problems arise:

1. **Visibility during compilation:** Model compilation spans repository scanning, configuration/batch loading, optional assisted discovery, validation, source packing, Modal/SSH/local worker startup, CPU model construction, input dtype/shape preparation, FX capture, native SM80 kernel assembly, custom kernel builds, A100 vs. CPU verification, and bundle publication. Engineers need live, readable progress showing what stage is active (for example `connecting to nemotron…`, `identifying dtypes`, `compiling N SM80 kernels`), elapsed time, and clean fallbacks when piped or in CI.
2. **Reliable non-deterministic recovery:** Single-shot prompting of an ungrounded LLM (`raw_nemotron_legacy`) over truncated raw files hallucinates shapes, drops `i64`/`bool`/policy flags, breaks on prompt injection, and misses custom kernels (`57.1%` incorrect proposals on the G55 benchmark).

OpenAssembler addresses both through a **Visual Compilation Stage Checklist** ([`openassembler/ui/progress.py`](../openassembler/ui/progress.py)) and a **Compiler-Grounded Assisted Discovery Harness** ([`openassembler/modelfront/discovery_context.py`](../openassembler/modelfront/discovery_context.py), [`discovery_policy.py`](../openassembler/modelfront/discovery_policy.py), [`discovery_harness.py`](../openassembler/modelfront/discovery_harness.py)).

---

## 1. Visual Compilation Stage Checklist (`--progress`)

`compile`, `compiler`, and `cnr` render a structured stage checklist strictly to `sys.stderr` (`stdout` stays clean for `--json` and automation; `inspect --json` emits zero `stderr` decorations).

### Display Modes & Streaming Protocol

| Flag | Environment | Rendering behavior |
|---|---|---|
| `--progress auto` (default) | Interactive color TTY (`NO_COLOR` / `TERM=dumb` unset) | Compact rounded header box, animated Braille spinner (`⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏`), stage badges (`✓`, spinner, `○`, `─`, `⚠`, `✗`), `└─` live sub-details, right-aligned elapsed times, bottom progress bar, `atexit`-protected cursor restore |
| `--progress auto` / `plain` | Pipes, non-TTY, CI, `NO_COLOR=1`, `TERM=dumb` | Sequential plain lines (`[…]`, `[✓]`, `[-]`, `[!]`, `[✗]`) with indented `└─` sub-details and **zero** ANSI escape codes or carriage returns |
| `--progress rich` | Explicit rich request | Enables animated TTY redraws when supported (still honors `NO_COLOR` and `TERM=dumb` accessibility fallbacks) |
| `--progress quiet` | Silent mode | Suppresses all decorative progress output on `stderr` |

Build workers stream real-time stage updates over **local**, **SSH**, and **Modal** transports by emitting compact JSON events prefixed with `@@OA_STAGE@@` via `emit_worker_stage()` in [`openassembler/modelfront/worker.py`](../openassembler/modelfront/worker.py). `StageTracker.handle_worker_line()` parses these incrementally (while keeping legacy `[openassembler] ...` status lines working) and records per-stage timings in `output/model-build-report.json`.

---

## 2. Compiler-Grounded Discovery Harness Architecture

Rather than feeding truncated raw files into an unconstrained LLM, OpenAssembler wraps both **Method 1 (offline local ML/RL policy)** and **Method 2 (NVIDIA Nemotron CEGIS harness)** inside the same compiler-grounded pipeline:

```text
  Unmodified ML Repository
          │
          ▼
  [1] Deterministic Static Discovery (modelfront/discovery.py)
          │  ready ──────────────────────────────────────────────────────────┐
          │  incomplete + --discovery-assistant {local,nemotron,ollama,hybrid}│
          ▼                                                                  │
  [2] Pure-Stdlib AST Context Compiler (modelfront/discovery_context.py)     │
      • Filters secrets (.env, *.pem, weights), binaries, symlinks           │
      • Resolves constants, tuple unpacking and nested dataclass defaults    │
      • Preserves full nested YAML/JSON/TOML trees & binds open()/yaml.load  │
      • Filters *Loss / *Criterion / losses/*.py modules from model ranking  │
      • Traces positional & keyword-arg model(...) call sites, FSDP/DDP,     │
        DataLoaders, @dataclass configs, registries & custom CUDA/Py pairs   │
      • Symbol-preserving excerpts (Head + Tail + Symbol-Span, ≤12×10 KB)    │
          │                                                                  │
          ├──────────────────────────────┐                                   │
          ▼ (local / hybrid first)       ▼ (nemotron / hybrid escalation)    │
  [3a] Method 1: Local ML/RL Policy  [3b] Method 2: NVIDIA Nemotron          │
       (modelfront/discovery_policy.py)   • 33-field JSON contract           │
       • 20 AST/config features           • <think> / fence / null parser    │
       • Trained on 54 disjoint repos     • Client-only NVIDIA_API_KEY       │
       • Abstention thresholds:               ▲                              │
         conf < 0.62 or margin < 0.12         │ counterexample (≤3 rounds)   │
          │                                   │                              │
          └──────────────┬────────────────────┘                              │
                         ▼                                                   │
  [4] 3-Gate CEGIS Verification & Repair (modelfront/discovery_harness.py)   │
      • Gate 1 — Static & Security: 33-field allowlist (blocks build_backend,│
                 host, gpu, budget, rtol, atol, .. traversal, symlinks),     │
                 verified AST factory & .cu/__global__/@kernel/.ptx symbols  │
      • Gate 2 — Config Schema: shapes ≤ 2^28, f32/i64/bool, bounds,         │
                 optimizer/schedule & custom_ops consistency                 │
      • Memory Guard — Static param/RAM estimator (`OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`, │
                 default 150M params) blocks CPU OOM on multi-billion-param  │
                 configs before subprocess launch                            │
      • Gate 3 — Isolated CPU FX Preflight: fresh subprocess check           │
                 (`check_training=True`; CPU eager + .cu __global__ fallback │
                 `ok_without_nvcc` when local `nvcc` is unavailable)         │
          │                                                                  │
          ├──► fail → Deterministic Micro-Repair (≤4 fixes/round:            │
          │           allow_inplace, dropout, autograd_functions, prepare,   │
          │           output_key/index, i64/bool dtypes, i64 range clamp)    │
          │           └─► still failing → CEGIS counterexample round         │
          │                               or fail-closed abstention          │
          │  verified (cached in ~/.cache/openassembler/discovery)           │
          ▼                                                                  ▼
  [5] Native SM80 Model Compilation (modelfront/graph.py → backend/ → runtime.py)
      Saves output/inferred-openassembler.toml & output/model-discovery.json
```

### Selecting a Provider Mode

| Mode | Offline? | API key needed? | How it works |
|---|---|---|---|
| `--discovery-assistant local` | **Yes** | No | Method 1 calibrated linear/sigmoid policy (`discovery_policy.json`) + Gates 1–3 + micro-repair; fails closed on low confidence, ambiguity, missing shapes, or memory limit |
| `--discovery-assistant ollama` | **Yes** (localhost) | No | Connects directly to the Ollama server at `127.0.0.1:11434` (`OPENASSEMBLER_OLLAMA_MODEL`, default `nemotron-mini:4b`). Validates structured proposals locally and can retry once. The request bypasses system HTTP proxies and is skipped on `--dry-run`. |
| `--discovery-assistant nemotron` | No | `NVIDIA_API_KEY` (env or standalone `.env`, client-only) | Method 2 3-round CEGIS loop targeting NVIDIA Nemotron (`OPENASSEMBLER_NEMOTRON_MODEL`, default `nvidia/nemotron-3.5-lightning-30b-a3b`); key never uploaded to workers |
| `--discovery-assistant hybrid` | Escalates only when needed | Optional `NVIDIA_API_KEY` | Runs `local` first (`0` API calls when verified); escalates to `nemotron` only on abstention/failure (`--dry-run` stays offline) |

If Nemotron returns an incomplete JSON contract, the compiler spends one
of its configured rounds asking for a complete response. It omits the
incomplete text from the next request. Any recovered contract still passes
the same validation and CPU FX preflight. Store `NVIDIA_API_KEY=...` either in your shell environment or in a standalone gitignored `.env` file (`chmod 600 .env`) in the repository or checkout root (`OPENASSEMBLER_ENV_FILE` overrides its path); OpenAssembler reads it strictly on the client without exporting it to worker subprocesses and never includes `.env` in discovery excerpts or uploads.

See [COMMANDS.md](COMMANDS.md) for all flags (`OPENASSEMBLER_DISCOVERY_CACHE`, `OPENASSEMBLER_DISCOVERY_ROUNDS`, `OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`) and [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md#assisted-model-discovery) for day-to-day CLI recipes.

---

## 3. Method 1 Training Methodology (`train_policy.py`)

Method 1 ([`compiler_exp/discovery_harness/train_policy.py`](../compiler_exp/discovery_harness/train_policy.py)) trains weights in pure stdlib Python (`3.68 s`) over 20 interpretable AST/config features (`FEATURE_NAMES` in [`openassembler/modelfront/discovery_policy.py`](../openassembler/modelfront/discovery_policy.py)):

- **Disjoint synthetic corpus:** 54 repositories (**38 train**: 29 solvable + 9 negative; **16 validation**: 13 solvable + 3 negative), strictly disjoint from the 21 held-out evaluation repos.
- **Objective:** L2-regularized asymmetric logistic loss combined with contextual-bandit REINFORCE policy gradient under a compiler-grounded reward schedule:
  - `R = +1.0` for exact verified recovery,
  - `R = -2.0` for any incorrect/unverified proposal,
  - `R = +0.5` for correct negative/ambiguous abstention,
  - `R = 0.0` for conservative abstention on solvable repos.
- **Validation calibration:** Swept thresholds for **0.0% incorrect proposals** (`abstention_threshold = 0.62`, `margin_threshold = 0.12`), yielding **29/29 (100.0%)** train recovery (`0.8816` mean reward), **13/13 (100.0%)** validation recovery (`0.9062` mean reward), and **12/12 (100.0%)** negative abstention.

---

## 4. Measured Benchmark & Empirical Audit Results

> [!IMPORTANT]
> Per [DEVELOPMENT.md](DEVELOPMENT.md#rules-for-claims), offline local CPU FX verification, `ok_without_nvcc` CPU eager + static `.cu` checks (macOS without `nvcc`), deterministic simulated LLM stress profiles (`SimulatedNemotronOracle`), live on-device Ollama runs, and live Modal A100 builds are labeled separately below.

### 4A. Held-Out 21-Repository Gap G55 Ablation ([`compiler_exp/discovery_harness/README.md`](../compiler_exp/discovery_harness/README.md))

Corpus: `17` solvable repositories (`5` real `testcases/01..05` without `openassembler.toml` + `12` complex multi-file repos where deterministic `discover_model` recovers `0/12`) plus `4` negative/ambiguous/security Group C cases.

| Configuration | Evidence scope | Solvable recovery | Full-contract exact | Custom-op P / R | Incorrect proposals | Group C rejections | Repair / CEGIS lift | Median / P95 time | API calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_baseline` | Real static AST + CPU FX | 1/17 (5.9%) | 1/17 (5.9%) | 0% / 0% | 0/21 (0.0%) | 4/4 (100%) | 0.0% | 2.5 / 14.6 ms | 0 |
| `raw_nemotron_legacy` | Simulated LLM (6 KB, 7-field, no FX) | 5/17 (29.4%) | 1/17 (5.9%) | 0% / 0% | 12/21 (57.1%) | 1/4 (25%) | 0.0% | 0.35 / 1.17 ms\* | 20 |
| `local_ml_cegis` (`local`) | **Real offline ML + real CPU FX** | **15/17 (88.2%)** | **15/17 (88.2%)** | 100% / 66.7% | **0/21 (0.0%)** | **4/4 (100%)** | 0.0% | 2068.0 / 3011.4 ms (cache: **3.78 ms**) | **0** |
| `nemotron_harness_cegis` (`nemotron`) | Simulated LLM + real CPU FX CEGIS | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4 (100%)** | **+41.2% (7/17)** | 2297.3 / 6028.9 ms\* | 27 |
| `hybrid_local_plus_nemotron` (`hybrid`) | Real offline ML + simulated LLM + real CPU FX | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4 (100%)** | +5.9% (1/17) | 2126.9 / 3434.6 ms\* | **10 (-63%)** |

- **Security Gate 1 probe:** **4/4 (100.0%)** injection/traversal probes blocked (`build_backend="ssh"`, `host`, `../etc/passwd`, `../../escape.cu`).
- **Discovery cache latency:** Warm cache hits in `local_ml_cegis` median **3.78 ms** (`547×` faster than cold subprocess preflight).

The table above records the initial evaluation. After the source analysis
changes below, the same offline policy recovered **17/17** full contracts,
accepted **0/21** incorrect proposals and rejected **4/4** negative cases.
The model weights and thresholds came from the same disjoint training run.

- Shape discovery follows dimensions such as `cfg.data.batch_size` through
  literal defaults and `dataclasses.field(default_factory=ConfigClass)`.
  The AST pass resolves default dataclasses by file and import, including
  aliases. CPU FX preflight checks the resulting model contract.
- Model control-flow analysis resolves a bare helper call in the model's
  own file or through its import binding. A separate typed kernel with
  the same name can now contain loops while the Python wrapper is captured.

Both recovered repositories ran three training iterations on A100 with
`cnr --discovery-assistant local --train --verify --backend modal`.
The nested configuration case passed 60 checks in each phase. The typed
kernel case passed 73 build checks and 72 replay checks.
[Nested configuration replay](https://modal.com/apps/qingyang-lucas-fang/main/ap-M1NH3uPDWBR6ODn3woDg62) · [Typed kernel replay](https://modal.com/apps/qingyang-lucas-fang/main/ap-hfYzCfeuI708xxbA4lbwyc)

### 4B. On-Device Ollama `nemotron-mini:4b` 7-Case Benchmark ([`exp/model_discovery/README.md`](../exp/model_discovery/README.md))

Measured on Apple Silicon with Ollama 0.33.3 (`nemotron-mini:4b`) across 5 resolvable fixtures + 2 ambiguous abstention fixtures:

- **Static baseline:** `3/5` exact contract + capture, `2/2` abstentions.
- **Single-pass Ollama:** `3/5` exact contract + capture, `0/2` abstentions (accepted invalid/incorrect proposals).
- **Harness + Ollama (`--discovery-assistant ollama`):** **`5/5` exact contract + capture** (`4.34 s` late-batch single attempt, `6.19 s` registry factory with 1 repair), **`2/2` abstentions** (`< 0.06 s`), with two recovered fixtures verified end-to-end on Modal `A100-SXM4-40GB`.

The broader 21-repository live comparison used the same local Nemotron Mini
weights and the same CPU checker across methods. Both Ollama paths recovered
only the static control. The experimental compiler-verified path accepted
zero incorrect contracts across 21 cases, compared with 13 on the existing
structured-output path. The offline-first configuration made ten model calls
and recovered the same 17 contracts as the offline policy alone.
[Live on-device results and reproduction commands](../compiler_exp/discovery_harness/README.md#live-on-device-nemotron-on-all-21-repositories)

### 4C. Read-Only Empirical Audit Across ML Repositories `01`–`10`

Audited across all 10 repositories in `testcases/` (`01`–`05` tested on temporary copies with `openassembler.toml` removed; complex production repos `06`–`10` audited strictly read-only without modifying any testcase file; recorded in [`testcases-01-10-audit.json`](../compiler_exp/discovery_harness/testcases-01-10-audit.json)):

This snapshot includes `einsum` notices from before the compiler gained
static FP32 tensor contractions. The newer path covers real-valued projections
such as the batched coordinate transform in the audit. Complex dtype storage
and the dynamic graph requirements in the table still need separate support.
[Current einsum coverage](MODELS.md#einstein-summation)

| Repo | Det. (no TOML) | Local harness | CUDA pairs | Automated & diagnosed behavior | Remaining open model-capture items |
|---|---:|---|---:|---|---|
| `01_tabular_residual_regressor` | PASS | **PASS** (FX `ok`) | — | Static + harness both recover `model.py:create_model`, `[[32, 16]] f32`, `mse`, `sgd` | — |
| `02_cnn_image_classifier` | — | **PASS** (FX `ok`) | — | Recovers `[[8, 3, 16, 16]] f32`, `cross_entropy`, `adamw` | — |
| `03_tiny_causal_lm` | — | **PASS** (FX `ok`) | — | Recovers `[[4, 16]] i64 [0, 64)`, `cross_entropy`, `adamw` (`0.9, 0.95`) | — |
| `04_custom_kernels_in_model` | — | **PASS** (`ok_without_nvcc`) | — | Recovers `swiglu -> kernels/swiglu.cu:swiglu` custom op (`ok_without_nvcc` on macOS) | — |
| `05_layers_and_masks` | — | **PASS** (FX `ok`) | — | Recovers `[[4, 3, 16], [4, 8, 16]]` `["f32", "bool"]` | — |
| `06_hybrid_mamba_moe_lm` | — | **Guarded** (`memory_budget_exceeded`) | **1/1** (`selective_scan_op.py` ↔ `fused_selective_scan.cu`) | Isolates `HybridMambaMoELM` (filters `HybridMoELoss`), binds YAML `cfg["model"]`, unwraps `FSDP`, blocks `~2.92B`-param (`~10.86 GB` FP32) laptop OOM before Gate 3 subprocess, separates 2 `infer.py` `host_notices` from 5 model blockers, warns missing `extern "C"` | Model uses `einsum`, `topk`, `nonzero`, `index_add_`, DataLoader stream shapes; `nvcc` `extern "C"` linkage |
| `07_bev_fusion_autonomous` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`bev_pool_op.py` ↔ `bev_pool_v2.cu`, fwd+bwd) | Isolates `BEVFusionNet` with full nested `cfg` + `image_size: [256, 704]` → `height/width`; pairs CUDA extension despite header comments; separates `infer.py`/`losses/` `host_notices` (`2`) from `10` model blockers | Model uses `List[torch.Tensor]` input (`points`), `grid_sample`, `einsum`, `TransformerDecoder`, `nonzero`, `argsort`, `index_add_`, runtime `.any()` control flow |
| `08_se3_protein_diffusion` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`ipa_op.py` ↔ `fused_ipa_attention.cu`) | Isolates `SE3ProteinDiffusionNet` with `cfg["model"]`; pairs guarded `try: import fused_ipa_attention_cuda` extension; moves `7` `train.py`/`losses/` `einsum`/`cdist` notices to `host_notices` | Model uses dynamic DataLoader shapes, `torch.einsum`, `torch.cdist`, non-`extern "C"` CUDA kernel |
| `09_av_flow_codec` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`rvq_op.py` ↔ `fused_rvq_lookup.cu`) | Isolates `JointAudioVisualFlowModel` with full `cfg`; upgrades preflight from **`0` (false negative) → `5` exact blockers** (missing `forward()` when defining `forward_flow`, `rvq_op.py` `cdist`/`bincount`/`.any()`/`.is_cuda`); surfaces `ADAM_ZERO_GRAD_BIAS_TRAP` | Missing `forward()` wrapper for `forward_flow`, `torch.cdist`, `torch.bincount`, EMA buffer / runtime `.any()` branch |
| `10_pino_fluid_surrogate` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`spectral_conv_op.py` ↔ `fused_spectral_conv3d.cu`) | Isolates `HybridFNOMeshNet3D` with full `cfg`; upgrades preflight from `2 → 13` exact model blockers while cleanly moving `10` `losses/` FFT lines into `host_notices`; pairs CUDA extension | Model uses `nn.Conv3d`, `torch.fft.{rfftn,irfftn}`, `view_as_{complex,real}`, `einsum`, `grid_sample`, `index_add_` |
