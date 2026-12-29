# Development

## Setup

Users install with Homebrew ([GETTING_STARTED.md](../guides/GETTING_STARTED.md)). For work
on this checkout:

```sh
python3 -m venv .venv   # or: uv venv .venv
.venv/bin/pip install -e . pytest   # or: uv pip install --python .venv/bin/python -e . pytest torch numpy pyyaml
env/fetch_cuda.sh                 # downloads CUDA 12.8 tools and checks hashes
env/cuda.sh ptxas --version       # on macOS this runs inside Colima (colima start)
```

Keep `.venv/` as the working virtual environment and reserve `.env` strictly as a
standalone gitignored secret file (`chmod 600 .env`, e.g. `NVIDIA_API_KEY=...`)
rather than a virtualenv directory.

On Linux the wrapper also uses a toolkit on `PATH` or `OPENASSEMBLER_CUDA_HOME`.
Model tests need CPU PyTorch in the same environment (the GPU worker pins
PyTorch 2.7.1 with CUDA 12.8). Windows is not supported.

## Checks

```sh
.venv/bin/python -m pytest -q
.venv/bin/python tools/check_docs.py   # links, anchors, STATUS headline table, every CLI flag in COMMANDS.md
.venv/bin/python -m openassembler status
```

Model kernel tests run PTX and OA SASS through independent emulators and repeat
SASS execution with poisoned registers. Some tests need CUDA tools or generated
probe fixtures. Generate SM80 probes with `python tools/build_corpus.py sm_80`
in a scratch checkout (rewrites the tracked encoding corpus). Generate the
factorization fixture with `python tools/fastmm_import.py` in an environment
with NumPy.

Run the zero-TOML A100 fixture tests on a Linux A100 with CUDA tools and PyTorch
installed, or set the backend to `modal` or an SSH alias:

```sh
OPENASSEMBLER_TEST_A100_BACKEND=local .venv/bin/python -m pytest -q tests/test_arbitrary_repos_modal.py
```

Record the test count and skipped fixtures alongside the toolkit and device. See
the [A100 benchmark review](../../exp/triton_parity/a100_review/README.md) for the
whole-model comparison command and generated-kernel Compute Sanitizer check.

## Rules for compiler changes

1. Read the relevant source, tests, and raw evidence before changing a path. The
   only validated target is SM80; other architectures need their own encoding and
   hardware evidence.
2. Treat NVIDIA tools as black-box oracles: recover encodings from real corpus
   variation, bit flips, and disassembly. Never guess fields or hand-edit generated
   tables in `specs/`; never decompile or redistribute NVIDIA binaries.
3. Keep proven dependencies (async copy, register, LDSM, HMMA, barriers). An
   emulator pass or short listing does not prove a schedule is safe on hardware.
4. Correctness before speed. Failed gates stay failed: do not loosen tolerances,
   change optimizer policy, or widen resource limits to admit a faster result.
5. Promote through normal compiler and CLI paths with regression tests.
   Production code must not import `exp/` or `compiler_exp/`. Unsupported cases
   fail with a diagnostic; there is no vendor GPU fallback.
6. Experiments go in `exp/` (kernel and model performance) or `compiler_exp/`
   (compiler coverage), with their raw results.

## Rules for claims

- **Evidence levels are distinct**: parsing/assembly, functional emulation,
  hardware correctness (identified device, complete outputs, stated tolerance),
  and performance. Always state which level a claim rests on.
- **Performance** requires correctness first, matched work and precision, paired
  runs on the same device, repeated samples, and a stated boundary (kernel vs.
  whole step, including conversions, packing, launches, and optimizer work).
- **Comparators measure different things**: same-PTX `ptxas` compares backends;
  `cuBLAS` compares against a library that may pick different algorithms;
  `Inductor`/`Triton` compares whole-model compilers.
- Speedup is `reference_time / candidate_time`. Do not pool A100 40 GB and 80 GB
  results; trust the worker's reported device.

## Documentation ownership

All project documentation (except root `README.md` and directory-local `README.md`s)
lives inside `docs/`:

| Path | Owns |
|---|---|
| `README.md` (root) | High-level overview, quick install, demo, top-level navigation |
| `docs/README.md` | Documentation portal, audience reading paths, two-route Mermaid map, verification matrix |
| `docs/STATUS.md` | Headline table (`openassembler status`), test/sanitizer gates, `G01`–`G59` gaps, acceptance criteria |
| `docs/RELEASE_NOTES.md` | Current release highlights (`v1.0.1` packaging / `v1.0.0` compiler, December 2026) |
| `docs/guides/GETTING_STARTED.md` | Install, backends (`modal`, SSH, `local`, Colima), first builds, troubleshooting |
| `docs/guides/ML_REPO_GUIDE.md` | Engineer playbook: preflight, overrides, `--example-batch`, `@kernel`/`custom_op`, troubleshooting |
| `docs/guides/ML_REPO_AGENT_PROMPT.md` | Copy-paste prompts for AI coding agents adapting ML repositories |
| `docs/guides/DISCOVERY_HARNESS.md` | Live CLI checklist (`--progress`), assisted discovery (`--discovery-assistant`), G55/Ollama/repo audits |
| `docs/reference/COMMANDS.md` | Every CLI command, option, and `--spec` schema (checked by `tools/check_docs.py`) |
| `docs/reference/MODELS.md` | PyTorch model discovery, `[model]` TOML schema, ops matrix, numerics, CUDA graphs, Python API |
| `docs/reference/KERNELS.md` | Typed Python `@kernel`/`@device`, PTX, CUDA C/C++, `gemm`, `rowwise`, and parallel builds |
| `docs/architecture/ARCHITECTURE.md` | Compiler/runtime internals across all modules (`pyfront`/`cppfront`/`ptx`/`modelfront` → `backend`/`isa`/`container`/`emu`/`runtime`) |
| `docs/architecture/SM80_NOTES.md` | Black-box A100 microarchitecture, 128-bit word, latencies, `HMMA` numerics, and `ncu` findings |
| `docs/architecture/DEVELOPMENT.md` | Contributor setup, test suites, compiler/claim rules, doc ownership, and Homebrew release automation |
| `docs/research/BENCHMARKS.md` | Consolidated A100 performance & parity benchmark tables across models, fusion, indexing, and precision modes |
| `docs/research/RESEARCH.md` | Experimental campaign synthesis and the complete 82-idea outcome ledger |
| `docs/research/openassembler_explorer.html` | Interactive visual explorer for pipeline, benchmarks, SM80 ISA, and docs |
| `docs/evidence/` | SHA-256-indexed hardware evidence records (including `a100-mma/encoding/` checked by `tensor_encoding.py`) |

When behavior changes, update the single owning page in the same change rather than
duplicating paragraphs or appending dated changelog walls. Raw campaign outputs belong
in `exp/` or `compiler_exp/`, with summary numbers promoted cleanly to `BENCHMARKS.md`
and `STATUS.md`. When a doc and the source disagree, the source wins; fix the doc.

## Publishing updates

Pushing to `main` triggers `.github/workflows/homebrew-formula.yml` (`tools/bump_formula.py`),
pointing `Formula/openassembler.rb` at the pushed commit, recording its SHA-256, and bumping
`revision` (or taking `__version__` from `openassembler/__init__.py`). Manual publish:

```sh
python tools/bump_formula.py --commit origin/main
git commit -m "Homebrew formula: publish" -- Formula && git push
```

Bump `__version__` in `openassembler/__init__.py` and `pyproject.toml` for a
user-visible release. Keep those two files, `openassembler --version`, and the
git tag in agreement. The source archive must include `corpus/sm_80/pairs.jsonl`
so Homebrew can build without fetching older commits. GitHub tag archives omit
`exp/`, `compiler_exp/` and `visualizations/` via `.gitattributes` `export-ignore`.
The formula excludes `exp/`, `testcases/`, and NVIDIA binaries.

## Glossary

| Term | Meaning |
|---|---|
| PTX | NVIDIA's virtual GPU assembly |
| SASS | The GPU's real machine instructions, including scheduling controls |
| cubin | Loadable CUDA binary: SASS plus ELF metadata |
| Warp / CTA | 32 threads / a thread block of one or more warps |
| HMMA, LDSM, LDGSTS | Tensor-core multiply-accumulate; shared-to-register matrix load; async global-to-shared copy (`cp.async`) |
| Scoreboard | Hardware dependency tracking for variable-latency instructions |
| RAW / WAR | Read-after-write / write-after-read dependency |
| Canary | Guard data around a buffer to catch out-of-bounds writes |
| RCR GEMM | Row-major `A[M,K]`, `B[N,K]`, FP32 `C = A @ B.T` |
