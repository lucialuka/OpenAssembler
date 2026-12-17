# A100 (`SM80`) Performance & Parity Benchmarks

Measured on NVIDIA A100 (`SM80`) under the evidence boundaries defined in
[DEVELOPMENT.md](../architecture/DEVELOPMENT.md#rules-for-claims). Every OpenAssembler
production execution runs **100% OpenAssembler-generated SASS** with zero Triton,
Inductor, `ptxas`, or cuBLAS fallback.

- Raw A100 kernel & follow-up logs: [`exp/triton_parity/a100_review/README.md`](../../exp/triton_parity/a100_review/README.md)
- Reproducible 10-repository Modal benchmark: [`exp/full_ml_benchmark/README.md`](../../exp/full_ml_benchmark/README.md)
- Assisted discovery evaluation: [`compiler_exp/discovery_harness/README.md`](../../compiler_exp/discovery_harness/README.md)

---

## 1. Whole-Model Benchmark Suite (`exp/full_ml_benchmark/`, 10 Repos × 3 Scales)

*Initial 60-case Modal A100 sweep (`Inductor / OA >= 1.0` counts as parity or faster; attempted failures remain in the denominator):*

| Scale | Inference passing | Inference >= Inductor | Training passing | Training >= Inductor | Notes |
|---|---:|---:|---:|---:|---|
| Small | `9/10` | `9/10` | `10/10` | `9/10` | — |
| Standard | `9/10` | `9/10` | `10/10` | `6/10` | — |
| Large | `9/10` | `2/10` | `7/10` | `3/10` | Follow-up large inference rerun passed `10/10` OA correctness gates (paired Inductor medians remained lower); Large ViT training numerical gate (`8.65e-5` diff after AdamW step 1) remains open |

---

## 2. Whole-Model Latency & Speedup vs. Inductor (Latest A100 Reruns)

| Model / Workload | Scale & mode | Prior OA | Latest OA | Inductor | Speedup vs. Inductor |
|---|---|---:|---:|---:|---:|
| MobileNet | Small inference | — | `132 µs` | — | `3.43×` |
| MobileNet | Standard inference | — | `232 µs` | — | `2.31×` |
| MobileNet | Large inference | `4.74 ms` → `1.01 ms` → `995 µs` | `695 µs` | `619 µs` | `0.89×` |
| MobileNet | Standard training (with running-state checks) | — | `2.20 ms` | `2.80 ms` | `1.27×` |
| MobileNet | Large training | `32.60 ms` → `13.25 ms` → `8.80 ms` → `7.89 ms` | `6.65 ms` | `3.19 ms` | `0.48×` |
| CNN Energy | Large inference (dense FP32 rerun) | — | `704 µs` | `424 µs` | `0.60×` |
| CNN Energy | Large training | `4.26 ms` | `2.79 ms` | `1.70 ms` | `0.61×` |
| Residual Regression | Large inference (dense FP32 rerun) | — | `1,196 µs` | `745 µs` | `0.62×` |
| Ragged Recommender | Standard training (Colab) | `8.286 ms` | `2.552 ms` (`3.25×` vs prior) | `2.438 ms` | `0.96×` |
| Ragged Recommender | Standard training (Modal) | — | `2.212 ms` | `1.748 ms` | `0.79×` |
| Causal Decoder | Large inference (compact FP32 attn) | `1.89 ms` | `1.72 ms` | `1.29 ms` | `0.75×` |
| Llama Mini LM | Large inference (compact FP32 attn sweep) | — | `4.31 ms` | `2.56 ms` | `0.59×` |

*In the earlier 10-repository large inference sweep, CNN Energy and Geometric Attention beat Inductor, while Llama Mini LM had the largest absolute gap (`4.31 ms` vs `2.56 ms`).*

---

## 3. Colab A100-40GB 6-Repo Suite (`CUDA 13.0`, Dec 7, µs/step)

All 6 repositories (`12` configurations) passed on A100 (`CUDA 13.0.88`, `PyTorch 2.14.1+cu130`, `Triton 3.8.0`):

| Repository | Scale | Train (OA / Inductor) | Train ratio (`Inductor/OA`) | Inference (OA / Inductor) | Inference ratio (`Inductor/OA`) |
|---|---|---:|---:|---:|---:|
| `residual_regression` | Small | `375 / 1,796 µs` | `4.79×` | `103 / 375 µs` | `3.63×` |
| `residual_regression` | Standard | `440 / 1,750 µs` | `3.98×` | `138 / 387 µs` | `2.81×` |
| `cnn_energy` | Small | `437 / 1,803 µs` | `4.13×` | `114 / 490 µs` | `4.31×` |
| `cnn_energy` | Standard | `648 / 1,963 µs` | `3.03×` | `143 / 519 µs` | `3.63×` |
| `gated_forecaster` | Small | `526 / 2,339 µs` | `4.45×` | `100 / 345 µs` | `3.46×` |
| `gated_forecaster` | Standard | `533 / 2,224 µs` | `4.17×` | `101 / 323 µs` | `3.19×` |
| `causal_decoder` | Small | `1,086 / 2,936 µs` | `2.70×` | `147 / 506 µs` | `3.44×` |
| `causal_decoder` | Standard | `1,744 / 3,359 µs` | `1.93×` | `349 / 518 µs` | `1.49×` |
| `geometric_attention` | Small | `433 / 1,536 µs` | `3.55×` | `108 / 360 µs` | `3.35×` |
| `geometric_attention` | Standard | `516 / 1,635 µs` | `3.17×` | `133 / 371 µs` | `2.79×` |
| `ragged_recommender` | Small | `873 / 2,672 µs` | `3.06×` | `332 / 449 µs` | `1.35×` |
| `ragged_recommender` | Standard | `8,566 / 3,212 µs` | `0.37×` | `355 / 425 µs` | `1.20×` |

*(See Section 2 for the subsequent `ragged_recommender-standard` tiled backward training speedup to `2.552 ms` on Colab / `2.212 ms` on Modal; an unpromoted CAS scatter prototype in `compiler_exp/ragged_scatter/` also reached `2.808 ms`.)*

---

## 4. Fused Attention, KV-Cache Decode & `torch.einsum` Projections

| Kernel / Workload | Shape / Config | Prior / Unfused OA | Latest Fused OA | Inductor | Direct Triton | Notes |
|---|---|---:|---:|---:|---:|---|
| Fused short-query FP32 decode attn | `8,192` keys (`1 × 8 × 2` heads) | `931.71 µs` | `31.23 µs` | — | — | Temporaries cut `48.75 MiB → 264 KiB` |
| Full KV-cache append + decode attn step | `8,192` keys (`1 × 8 × 2` heads) | — | `54.27 µs` | `126.08 µs` | `34.69 µs` | `2.32×` faster than Inductor |
| Compact FP32 GQA attention | `8` Q heads, `4` KV heads, `128` tokens | `102.53 µs` | `61.95 µs` | `80.13 µs` | `51.71 µs` | Beats Inductor on 4 grouped shapes; beats Triton on 1/6 shapes |
| Small batched `torch.einsum("bnkj,bnij->bnki", ...)` | `16,385` pts (`2 × 6`, `3/3`) | `48.38 µs` | `8.96 µs` | `73.47 µs` | `8.19 µs` | `8.20×` faster than Inductor |

---

## 5. Shortlists, Indexing, `argmax` & Loss Kernels

| Kernel / Operation | Shape / Config | Prior / Unfused OA | Latest OA | Inductor | PyTorch / Triton |
|---|---|---:|---:|---:|---:|
| Selected `Linear + gather` (fwd) | `512×8192×512`, `16` picks | `391.55 µs` | `30.59 µs` | `326.14 µs` | Eliminates `16 MiB` forward tensor |
| Selected `Linear + gather` (fwd) | Batch `1`, `32768×1024`, `4` picks | — | `33.02 µs` | `103.55 µs` | — |
| Shortlist `Linear + gather` (fwd + bwd) | `512×8192×512`, `16` picks | `1,716.22 µs` | `279.30 µs` | `807.04 µs` | Bit-exact vs prior OA across 11 shapes |
| Shortlist `Linear + gather` + MSE + SGD | `512×8192×512`, `16` picks | — | `326.40 µs` | `860.42 µs` | Beats Inductor on 6/7 shapes |
| Shortlist `Linear + gather` + MSE + SGD | `32` rows | — | `75.52 µs` | `61.95 µs` | — |
| Shared linear shortlist (fwd) | `256×16384×256`, `8` picks | — | `9.86 µs` | `15.74 µs` (packed) | `12.29 µs` (Triton) |
| Shared linear shortlist packed (fwd) | `512×4096×512`, `512` picks | `73.73 µs` | `56.06 µs` | `44.03 µs` (packed) | `110.59 µs` (Triton) |
| Shared linear shortlist full SGD | `512×4096×512`, `512` picks | `785.14 µs` | `365.69 µs` | `591.66 µs` / `153.77 µs` (packed) | — |
| Shared shortlist fused grad + SGD | `128` picks (buffer reuse) | `212.11 µs` | `187.54 µs` | — | — |
| Shared shortlist fused grad + SGD | `512` picks (buffer reuse) | `348.91 µs` | `339.49 µs` | `147.82 µs` (packed) | Bit-exact vs split update |
| `torch.gather` (fwd / bwd) | `[512, 2048]`, `16` picks | `— / 57.22 µs` | `3.20 / 8.70 µs` | `3.33 / 11.78 µs` | — |
| `torch.gather` middle-axis (bwd) | `[64, 197, 64]`, `37` picks | `93.95 µs` | `10.50 µs` | `14.21 µs` | `12.67 µs` (PyTorch) |
| `torch.gather` middle-axis (bwd) | `[64, 197, 64]`, `131` picks | — | `22.02 µs` | `22.53 µs` | `19.33 µs` (PyTorch) |
| `index_select` (fwd / bwd) | `[512, 4096]`, `128` picks | `— / 710.91 µs` | `4.10 / 38.02 µs` | `4.10 / 18.56 µs` | — |
| `argmax` / `argmin` | `3 × 128,257` | — | `8.96 µs` | `40.58 µs` | `46.08 µs` (PyTorch) / `6.53 µs` (Triton) |
| `argmax` / `argmin` middle-axis | `4 × 67 × 97` | `22.53 µs` | `6.02 µs` | `9.98 µs` | — |
| Tiled FP32 MSE | `262,144` predictions | `67.84 µs` | `7.55 µs` | `16.00 µs` | `5.89 µs` (Triton) |
| Tiled FP32 MSE + 512-pick shortlist SGD | `512` picks | `894.86 µs` | `766.96 µs` | — | Bit-exact vs prior OA |

---

## 6. Precision Modes (`bf16_rne_f32_accum`, `tf32x3_f32_accum`) & Dense Conv / GEMM Kernels

| Mode / Kernel | Workload / Shape | Prior OA | Latest OA | Baseline / Control | Notes |
|---|---|---:|---:|---:|---|
| `bf16_rne_f32_accum` | Transposed `4096×1024` BF16 packing | `59.4 µs` | `17.7 µs` | — | — |
| `bf16_rne_f32_accum` | Bare `512×1024×4096` GEMM | `120.5 µs` | `57.2 µs` | — | — |
| `bf16_rne_f32_accum` | Full `512×1024×4096` linear | `177.0 µs` | `126.7 µs` | `156.4 µs` Triton / `77.4 µs` cuBLAS | Includes conversions/padding |
| `bf16_rne_f32_accum` | Causal Decoder (large) inference | `2.42 ms` | `0.76 ms` | — | Passed matrix checks; failed end-to-end tolerance |
| `bf16_rne_f32_accum` | Residual Regression (large) training | `1.30 ms` | `1.07 ms` | — | `72` prediction values outside CPU tol |
| `tf32x3_f32_accum` | Causal Decoder (large) inference | `1.725 ms` | `1.663 ms` | `1.292 ms` Inductor | Passed 7 isolated & 4 large-model checks |
| `tf32x3_f32_accum` | Llama Mini LM (large) inference | `4.243 ms` | `4.106 ms` | `2.419 ms` Inductor | Passed 7 isolated & 4 large-model checks |
| Dense FP32 conv (fwd) | CNN Energy selected layer | `951 µs` | `498 µs` | — | Bit-identical to prior OA |
| Dense FP32 GEMM (fwd) | `512×4096×1024` projection | `516 µs` | `318 µs` | `270 µs` cuBLAS | Bit-identical to prior OA |
| Dense FP32 GEMM (fwd) | `512×1024×4096` projection | — | `499 µs` | `253 µs` cuBLAS | — |
| FP32 conv weight gradient | CNN Energy large layer | `875 µs` | `422 µs` | `517 µs` cuDNN | `1.23×` faster than cuDNN |
| FP32 depthwise conv input gradient | MobileNet selected layer | `726 µs` | `49 µs` | — | `14.8×` speedup over prior OA |
| Standalone `gemm` (`44` contracts) | FP16/BF16 RCR (`1.03–2.46×` vs OA ref) | — | `36` tuned / `8` base | `ptxas` leads `42/42` fwd | `1.148×` fwd / `1.299×` bwd geomean gap to `ptxas` |
| Standalone `rowwise` (`58` contracts) | FP32 softmax / LayerNorm | — | `5` promoted CTAs | `1.03–1.13×` vs 4-warp OA | `1.089–1.874×` vs `ptxas` on selected shapes |

---

## 7. Assisted Discovery Harness Benchmarks (`G55` & On-Device Ollama)

| Suite & Mode | Recovery | Negative rejections | Incorrect proposals | Latency |
|---|---|---:|---:|---|
| Held-out 21-repo corpus (`--discovery-assistant local`, updated) | **`17/17`** | **`4/4`** | **`0/21` (`0.0%`)** | `3.78 ms` warm cache / `~2.07 s` cold |
| Held-out 21-repo initial (`local` / `hybrid` / `nemotron` sim) | `15/17` / `17/17` / `17/17` | `4/4` | `0/21` (`0.0%`) | `hybrid` cuts Nemotron API calls by `63%` (`27 -> 10`) |
| On-device Ollama `nemotron-mini:4b` (7-case suite) | **`5/5`** | **`2/2`** | `0/7` | `4.34–6.19 s` verified recovery |
| Deterministic static baseline (no assistant) | `1/17` | `4/4` | `0/21` | `2.5 ms` median |

See [DISCOVERY_HARNESS.md](../guides/DISCOVERY_HARNESS.md#4-measured-benchmark--empirical-audit-results)
for full ablation methodology and [`testcases/01`–`10`](../guides/DISCOVERY_HARNESS.md#4c-read-only-empirical-audit-across-ml-repositories-0110) repo-by-repo results.
