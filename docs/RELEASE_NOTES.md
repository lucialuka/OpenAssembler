# OpenAssembler `v1.0.1` Release Notes

`v1.0.1` is a packaging release: the git tag, `pyproject.toml`, `openassembler --version`, and Homebrew metadata all report `1.0.1`. The SM80 encoder corpus ships in the source archive, and `openassembler update` upgrades whichever Homebrew formula is installed (`openassembler` or the custom tap). Compiler behavior is unchanged from `v1.0.0`.

# OpenAssembler `v1.0.0` Release Notes

**Target Architecture:** NVIDIA A100 (`SM80`) — every launched GPU kernel is OpenAssembler-generated SASS with zero Triton, Inductor, `ptxas`, or cuBLAS fallback in the production route (`docs/STATUS.md`).

OpenAssembler `v1.0.0` delivers compiler-grounded assisted discovery for unmodified PyTorch repositories, a live CLI compilation stage UI, real batch replay (`--example-batch`), expanded native operator and precision support (`ConvTranspose1d/2d`, `BatchNorm` running state, static FP32 `torch.einsum`, `argmax`/`argmin`, `torch.gather`, `index_select`, `bf16_rne_f32_accum`, `tf32x3_f32_accum`), and major A100 fusion and kernel performance gains across decode attention, grouped/depthwise convolutions, shortlists, indexing, and reductions.

---

## 1. CLI Experience, Discovery & Replay

- **Live compilation stage checklist (`--progress`):** Added `--progress auto|rich|plain|quiet` on `compile`, `compiler`, and `cnr` ([COMMANDS.md](reference/COMMANDS.md), [DISCOVERY_HARNESS.md](guides/DISCOVERY_HARNESS.md)). Renders animated TTY spinners, elapsed timings, sub-details, and progress bars to `stderr` while streaming real-time `@@OA_STAGE@@` events across local, SSH, and Modal workers (`auto` falls back cleanly to plain ASCII under pipes/CI/`NO_COLOR`/`TERM=dumb`).
- **Compiler-grounded assisted discovery (`--discovery-assistant`):** Added `local` (offline ML/RL policy + isolated CPU FX verification, recovering **17/17** held-out solvable contracts with **4/4** negative rejections and `3.78 ms` warm cache), `ollama` (local `nemotron-mini:4b`), `nemotron` (3-round NVIDIA Nemotron CEGIS over a 33-field security allowlist), and `hybrid` (local-first escalation).
- **Discovery hardening & memory guard:** Resolves YAML configs, external loss files, nested `@dataclass` defaults, isolated helper functions matching `@kernel` names, PyTorch C++ extension `.cu` pairing diagnostics, and enforces a static `150M`-parameter CPU preflight guard (`OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`).
- **Representative batch replay (`--example-batch`):** Repeatable `--example-batch FILE.npz` compiles and verifies models with real correlated inputs and training targets from your pipeline.

---

## 2. New Operators & Precision Modes

- **Static `torch.einsum` (rank `0–8`):** Direct lowering with broadcasting, diagonal extraction, ellipses, first-order gradients, and fused small batched projections (`≤ 8` in/out features).
- **Transposed convolutions:** Native `ConvTranspose1d` and `ConvTranspose2d` (batched/unbatched, groups, static `output_padding`/`output_size`, full backward gradients).
- **`BatchNorm1d`/`2d`/`3d` running state:** Device-side `running_mean`, unbiased `running_var`, and `num_batches_tracked` updates with checkpoint persistence and SM80 conv backward speedups.
- **Index reductions & dynamic indexing:** Native FP32 `argmax`/`argmin` (full tensor or any static axis, ties & first-NaN preserving), checked `torch.gather`, compact `index_select` / `x[..., pos, :]`, and fused single-consumer `Linear + shortlist` inference/training (including fused SGD expansion up to 512 picks).
- **Fused short-query FP32 decode & additive SDPA masks:** Fuses 1–4 query rows and grouped-query KV caches up to `32,768` keys without materializing global score matrices, plus broadcast FP32 additive masks (`-inf`).
- **Model math modes (`--model-math`):** Added `bf16_rne_f32_accum` (native BF16 operands with 32×32 fused transpose-pack & FP32 accumulation/state) and opt-in `tf32x3_f32_accum` (compensated 3×TF32 forward projections).

---

## 3. A100 Performance Highlights

Full benchmark tables across all campaigns live in [BENCHMARKS.md](research/BENCHMARKS.md):

- **Short-query FP32 decode attention (`8,192` keys, `1 × 8 × 2` heads):** **`31.23 µs`** vs `931.71 µs` unfused OA (temporaries cut `48.75 MiB → 264 KiB`); full cache append + decode step measures **`54.27 µs`** vs `126.08 µs` Inductor.
- **Small batched `torch.einsum` (`16,385` pts):** **`8.96 µs`** vs `48.38 µs` unfused OA and `73.47 µs` Inductor (`8.20×` speedup).
- **MobileNet:** **`3.43×`** (small inf, `132 µs`), **`2.31×`** (std inf, `232 µs`), **`1.27×`** (std train, `2.20 ms` vs `2.80 ms` Inductor); large training improved `32.60 ms → 6.65 ms`.
- **Shortlists & indexing:** Selected `Linear + gather` (`512×8192×512`, `16` picks) **`30.59 µs`** fwd / **`326.40 µs`** MSE+SGD vs `326.14 / 860.42 µs` Inductor; `argmax` (`3×128,257`) **`8.96 µs`** vs `40.58 µs` Inductor; tiled MSE (`262,144`) **`7.55 µs`** vs `16.00 µs` Inductor.
- **Ragged Recommender & conv gradients:** Tiled deterministic `EmbeddingBag` grad improved std training `8.286 → 2.552 ms` on Colab (`3.25×` speedup); CNN Energy conv weight grad dropped `875 → 422 µs` vs `517 µs` cuDNN (`1.23×`).

---

## 4. Verification & Known Limitations

- **Verification:** `5,862` local tests passing; `24/24` Modal A100 zero-TOML repository cases passing; CUDA Compute Sanitizer (`memcheck`/`racecheck`/`synccheck`) clean across `9` projection, `16` decode, `64` index-reduction, `36` conv/wide-sum, and `32` `argmax` workloads; complex open-source testcases `testcases/06`–`10` added and audited.
- **Known gaps:** Large dense inference/training trails Inductor/cuBLAS; Large ViT step-1 AdamW tolerance (`8.65e-5` max diff) and end-to-end diagnostic tolerances on `bf16_rne_f32_accum` remain open ([STATUS.md](STATUS.md#known-gaps)).

```sh
openassembler update   # or: brew upgrade openassembler
```
