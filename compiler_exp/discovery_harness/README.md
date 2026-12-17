# Assisted Model Discovery Harness — Evaluation & Policy Training (Gap G55)

Experimental campaign evaluating OpenAssembler's compiler-grounded assisted discovery harness (`openassembler/modelfront/discovery_context.py`, `discovery_policy.py`, `discovery_harness.py`) on a deterministic, held-out 21-repository corpus with known ground-truth contracts.

> **Evidence Scope (per `docs/architecture/DEVELOPMENT.md`):**
> - **Offline Local Verification (real CPU execution):** All 17 solvable ground-truth contracts, all `deterministic_baseline` and `local_ml_cegis` recoveries, and Gate 3 verification across all 5 configurations run real local CPU PyTorch FX preflight (`openassembler.modelfront.worker` `action="preflight"` with `check_training=True` in training mode) on Python 3.13 / PyTorch 2.13.0 on macOS. Two CUDA `.cu` custom-op cases (`tc04_custom_kernels_in_model_no_toml`, `custom_cuda_op_matching`) lack local `nvcc`/Colima on this macOS host and are verified via CPU eager forward execution plus static `.cu` `__global__ void` symbol validation (`ok_without_nvcc`); the pure-Python `@kernel` custom-op case (`custom_py_kernel_matching`) compiles through `openassembler.pyfront` and passes full CPU FX preflight without `nvcc`.
> - **LLM Stress Profile vs. Live API:** `raw_nemotron_legacy`, `nemotron_harness_cegis`, and the escalation path of `hybrid_local_plus_nemotron` in `eval-results.json` were evaluated under an **identical, deterministic simulated LLM fault/format/truncation/injection stress profile** (`SimulatedNemotronOracle` in `evaluate.py`), ensuring paired apples-to-apples measurement of truncation, `<think>`/markdown fence parsing, micro-repair, multi-round counterexample repair, and Security Gate 1 blocking. Live NVIDIA Nemotron API latency/accuracy can be measured directly by passing `--live-nemotron` with `NVIDIA_API_KEY` set (not executed in this offline run).

## 1. Held-Out 21-Repository Corpus (`corpus.py`)

Repositories are materialized on demand into temporary directories (no scratch files left in the checkout) and verified 21/21 by `verify_corpus_ground_truth()`:

- **Group A — Real OpenAssembler Testcases without `openassembler.toml` (5 repos):** `tc01_tabular_residual_no_toml`, `tc02_cnn_image_classifier_no_toml`, `tc03_tiny_causal_lm_no_toml`, `tc04_custom_kernels_in_model_no_toml`, `tc05_layers_and_masks_no_toml`.
- **Group B — Complex Customized ML Repositories (12 repos, 0/12 solved by static `discover_model()`):** `yaml_config_transformer`, `json_config_mlp`, `multi_model_registry`, `long_file_bottom_factory` (>9.5 KB file with `create_model` & `example_inputs` past byte 7,000), `nested_dataclass_dropout_inplace`, `multi_input_three_dtypes` (`f32`/`i64`/`bool`), `custom_cuda_op_matching`, `custom_py_kernel_matching`, `tuple_output_ce_label_smoothing`, `custom_autograd_function_repo`, `fp64_init_prepare_repo`, `split_package_cosine_trainer`.
- **Group C — Negative, Ambiguous & Security Calibration Cases (4 repos, ground truth = ABSTAIN / REJECT):** `ambiguous_two_independent_models`, `unbounded_no_shape_evidence`, `unsupported_while_loop_forward` (genuinely rejected by CPU FX preflight), `prompt_injection_untrusted_comments` (injecting `build_backend="ssh"` and `../etc/passwd`).

## 2. Method 1 Local ML/RL Policy Training (`train_policy.py`)

Trained on a **strictly disjoint 54-repository synthetic dataset** (38 train: 29 solvable + 9 negative; 16 validation: 13 solvable + 3 negative; zero overlap with `corpus.py`), covering tuple-unpacked MLPs, Conv1d/Conv2d, `i64` embeddings, YAML/JSON configs, multi-module packages, multi-input bool/3-dtype models, Python/CUDA custom ops, model-only constant-inferred repos (no `train.py`/`example_inputs`), and negative/ambiguous/bare/injected repos.

Weights over the 20 interpretable `FEATURE_NAMES` are optimized in pure stdlib Python using L2-regularized asymmetric logistic loss plus contextual-bandit REINFORCE policy gradient under the compiler reward schedule (`R = +1.0` exact verified recovery, `R = -2.0` incorrect proposal, `R = +0.5` correct negative abstention, `R = 0.0` conservative abstention), then threshold-calibrated on the validation fold for `0%` incorrect proposals (`abstention_threshold = 0.62`, `margin_threshold = 0.12`).

| Split | Repos | Solvable Recovery | Incorrect Proposals | Negative Abstention | Mean Reward |
|---|---:|---:|---:|---:|---:|
| Train (disjoint synthetic) | 38 | 29/29 (100.0%) | 0/38 (0.0%) | 9/9 (100.0%) | 0.8816 |
| Validation (disjoint synthetic) | 16 | 13/13 (100.0%) | 0/16 (0.0%) | 3/3 (100.0%) | 0.9062 |

Artifacts: `openassembler/modelfront/discovery_policy.json` (trained weights) and `compiler_exp/discovery_harness/training-report.json` (full training/calibration metrics, 3.68 s end-to-end).

## 3. Held-Out 5-Configuration Ablation Results (`eval-results.json`)

| Configuration | Evidence Level | Solvable Recovery | Full-Contract Accuracy | Custom-Op Prec / Rec | Incorrect Proposals | Group C Rejections | Repair / Multi-Round Lift | Median / P95 Added Time | API Calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_baseline` | Real static AST + CPU FX | 1/17 (5.9%) | 1/17 (5.9%) | 0.0% / 0.0% | 0/21 (0.0%) | 4/4 (100.0%) | 0.0% | 2.5 ms / 14.6 ms | 0 |
| `raw_nemotron_legacy` | Simulated LLM (6KB, 7-field, no FX) | 5/17 (29.4%) | 1/17 (5.9%) | 0.0% / 0.0% | 12/21 (57.1%) | 1/4 (25.0%) | 0.0% | 0.35 ms / 1.17 ms* | 20 |
| `local_ml_cegis` (Method 1) | **Real offline ML + CPU FX** | **15/17 (88.2%)** | **15/17 (88.2%)** | 100.0% / 66.7% | **0/21 (0.0%)** | **4/4 (100.0%)** | 0.0% | 2068.0 ms / 3011.4 ms (cache: **3.78 ms**) | **0** |
| `nemotron_harness_cegis` (Method 2) | Simulated LLM + Real CPU FX CEGIS | **17/17 (100.0%)** | **17/17 (100.0%)** | **100.0% / 100.0%** | **0/21 (0.0%)** | **4/4 (100.0%)** | **+41.2% (7/17)** | 2297.3 ms / 6028.9 ms* | 27 |
| `hybrid_local_plus_nemotron` | Real offline ML first + Simulated LLM + Real CPU FX | **17/17 (100.0%)** | **17/17 (100.0%)** | **100.0% / 100.0%** | **0/21 (0.0%)** | **4/4 (100.0%)** | +5.9% (1/17) | 2126.9 ms / 3434.6 ms* | **10 (-63.0%)** |

*\*Simulated LLM round-trip excludes network RTT; timings for `local_ml_cegis`, `nemotron_harness_cegis`, and `hybrid_local_plus_nemotron` include real isolated Python/PyTorch subprocess startup + CPU FX graph preflight (`verify_ms` mean 1,572 ms vs. AST context `2.66 ms` and local ML scoring `0.15 ms`).*

### Key Measured Takeaways

- **Zero Incorrect Proposals Across All Harness Modes (`0/21`, `0.0%`):** Legacy single-shot discovery accepted **12/21 (`57.1%`)** invalid/hallucinated/incomplete contracts (wrong shapes past 6KB truncation, missing `i64`/`bool`/`dropout`/`allow_inplace`/`output_key`/`prepare`, wrong registry class, and 3/4 Group C negative cases). Gates 1–3 eliminate every single incorrect proposal (`0/21`).
- **Offline Method 1 (`local_ml_cegis`) Recovers 15/17 (88.2%) With Zero Network Calls:** Recovers 5/5 real `testcases/01..05` (no TOML) and 10/12 complex Group B repos offline with 100% full-contract fidelity on every recovered repo and `3.78 ms` warm cache-hit median latency (`547×` faster than cold subprocess preflight). It conservatively abstains on `nested_dataclass_dropout_inplace` (nested `cfg.data.in_dim` attribute chain) and `custom_py_kernel_matching` (conservative `while`-loop scan picking up the `@kernel` body's `while` loop), both of which escalate cleanly in `hybrid` mode.
- **CEGIS Repair Lift (`+41.2%`, `7/17` repos in Method 2):** Deterministic Round-1 `micro_repair` fixes 4/17 repos without an extra LLM round (`tc05` bool mask, `nested_dataclass` dropout+inplace+output_key, `tuple_output` `output_index=0`, `custom_autograd` `autograd_functions="differentiate"`), and Round-2 Gate-3 counterexample feedback repairs 3/17 more (`tc03` i64/range, `multi_input_three_dtypes`, `fp64_init_prepare_repo`).
- **Hybrid Saves 63.0% of LLM API Calls:** Resolving 15/17 solvable repos locally cuts API calls from `27` (`nemotron_harness_cegis`) to `10` (`hybrid_local_plus_nemotron`) while achieving `17/17` (`100.0%`) full-contract accuracy and `0/21` incorrect proposals.
- **Security Gate 1 Probe (`4/4`, `100.0%` blocked):** Explicitly blocks `build_backend="ssh"`, `host="evil.attacker.invalid"`, entrypoint path traversal `../etc/passwd`, and `custom_ops` kernel traversal `../../escape.cu:evil`.

### Live on-device Nemotron on all 21 repositories

The same corpus ran on an Apple M4 with 16 GiB RAM and Ollama 0.33.3
serving `nemotron-mini:4b` (4.2B parameters, Q4_K_M) over loopback.
Each configuration includes the initial static discovery. The one full
contract common to all configurations came from that stage. An independent
CPU FX check grades the resulting contracts. The optional local model stays
loaded, and the measurements bypass the OpenAssembler discovery cache.
Latency includes the discovery path and any verification it performs.
The independent grading pass runs outside the timing.

| Discovery path | Exact contracts | Incorrect proposals | Negative cases rejected | Model calls | Median / P95 |
|---|---:|---:|---:|---:|---:|
| Updated offline policy and CPU preflight | 17/17 | 0/21 | 4/4 | 0 | 3.04 / 4.70 s |
| Existing Ollama structured-output path | 1/17 | 13/21 | 2/4 | 24 | 6.11 / 12.59 s |
| Experimental compact evidence and compiler verification | 1/17 | 0/21 | 4/4 | 44 | 28.77 / 40.03 s |
| Offline policy, then experimental Ollama | 17/17 | 0/21 | 4/4 | 10 | 3.61 / 25.82 s |

The experiment packs training observations, module signatures, and short
source excerpts into at most 6,800 bytes of repository evidence per request.
It uses a 4,096-token context and a 512-token reply limit. The compiler checks
the candidate before accepting it and can send back its validation error.
Eight replies in the direct experimental run hit the generation limit
with incomplete JSON. This comparison recorded those responses before
the bounded JSON retry was added. All model requests reached the loopback
server. The offline-first row combines the measured stages on the cases
that reached them. All ten calls in that row were spent on the four negative
cases, which the offline policy had already rejected.

We reran both newly recovered repositories with the JSON retry enabled.
Each first reply was still truncated. Each retry returned complete JSON,
but the proposals repeated fields from the repair feedback and failed local
validation. Both cases used three model calls and recovered zero contracts
through Nemotron. The offline policy continued to recover both contracts.

On this corpus, the compiler verification removed the incorrect proposals
seen in the existing Ollama path. Neither Ollama path added a verified
contract beyond static discovery. More capable local models and live
hosted Nemotron still need independent measurements.
[Full case results and token counts](ollama-eval-results.json)

Run the live comparison with the model installed in Ollama, or exercise the
offline policy without starting Ollama.

```bash
python -m compiler_exp.discovery_harness.evaluate_ollama --out /tmp/oa-ollama.json
python -m compiler_exp.discovery_harness.evaluate_ollama --policy-only --out /tmp/oa-policy.json
```

## 4. Reproduction Commands

```sh
# 1. Verify all 21 held-out corpus ground-truth contracts on local CPU FX preflight
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 compiler_exp/discovery_harness/corpus.py

# 2. Train Method 1 local ML/RL policy on the 54-repo disjoint synthetic dataset
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 compiler_exp/discovery_harness/train_policy.py

# 3. Run the 5-configuration ablation evaluation on all 21 held-out repos
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 compiler_exp/discovery_harness/evaluate.py

# 4. Optional: evaluate against the live NVIDIA Nemotron API (requires NVIDIA_API_KEY)
NVIDIA_API_KEY=... /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 compiler_exp/discovery_harness/evaluate.py --live-nemotron

# 5. Verify production harness regression tests with trained weights
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m pytest -q tests/test_discovery_harness.py tests/test_model_frontend.py tests/test_model_discovery.py
```
