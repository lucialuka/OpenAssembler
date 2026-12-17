# Development

## Setup

Users install with Homebrew ([GETTING_STARTED.md](GETTING_STARTED.md)). For work
on this checkout:

```sh
python3 -m venv .venv   # or: uv venv .venv
.venv/bin/pip install -e . pytest   # or: uv pip install --python .venv/bin/python -e . pytest torch numpy pyyaml
env/fetch_cuda.sh                 # downloads CUDA 12.8 tools and checks hashes
env/cuda.sh ptxas --version       # on macOS this runs inside Colima (colima start)
```

Keep `.venv/` as the working virtual environment and reserve `.env` strictly as a standalone gitignored secret file (`chmod 600 .env`, e.g. `NVIDIA_API_KEY=...`) rather than a virtualenv directory.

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
in a scratch checkout. The generator also rewrites the tracked encoding corpus.
Generate the factorization fixture with `python tools/fastmm_import.py` in an
environment with NumPy.

Run the zero-TOML fixture tests on a Linux A100 with CUDA tools and PyTorch
installed. Set the same variable to `modal` or an SSH backend alias to run the
tests remotely.

```sh
OPENASSEMBLER_TEST_A100_BACKEND=local .venv/bin/python -m pytest -q tests/test_arbitrary_repos_modal.py
```

Record the test count and skipped fixtures alongside the toolkit and device.
Some historical campaigns keep raw results in Git-ignored directories. Their
documentation links to tracked audits when available. The benchmark review includes the whole-model comparison command and
the generated-kernel memory check. [A100 benchmark review](../exp/triton_parity/a100_review/README.md)

## Rules for compiler changes

1. Read the relevant source, tests and raw evidence before changing a path. The
   only validated target is SM80; other architectures need their own encoding and
   hardware evidence.
2. Treat NVIDIA tools as black-box oracles: recover encodings from real corpus
   variation, bit flips and disassembly. Never guess fields or hand-edit generated
   tables in `specs/`; never decompile or redistribute NVIDIA binaries.
3. Keep proven dependencies (async copy, register, LDSM, HMMA, barriers). An
   emulator pass or a short listing does not prove a schedule is safe on hardware.
4. Correctness before speed. Failed gates stay failed: do not loosen tolerances,
   change optimizer policy or widen resource limits to admit a faster result.
5. Promote through normal compiler and CLI paths with regression tests.
   Production code must not import `exp/` or `compiler_exp/`. Unsupported cases
   fail with a diagnostic; there is no vendor GPU fallback.
6. Experiments go in `exp/` (kernel and model performance) or `compiler_exp/`
   (compiler coverage), with their raw results.

## Rules for claims

- **Evidence levels are different things**: parsing/assembly, functional
  emulation, hardware correctness (identified device, complete outputs, stated
  tolerance) and performance. Say which one a claim rests on.
- **Performance** needs correctness first, matched work and precision, paired
  runs on the same device, repeated samples and a stated boundary (kernel vs.
  whole step, including conversions, packing, launches and optimizer work).
- **Comparators measure different things**: same-PTX ptxas compares backends;
  cuBLAS compares against a library that may pick different algorithms;
  Inductor/Triton compares whole-model compilers.
- Speedup is `reference_time / candidate_time`; 1.12× is about 10.7% less time.
  Do not pool A100 40 GB and 80 GB results; trust the worker's reported device.

## Documentation

| File | Owns |
|---|---|
| `README.md` (root) | What the project is, install, top-level navigation |
| `docs/README.md`, `docs/WIKI.md` | Role-based documentation map, high-level mental model, and verification boundaries |
| `docs/GETTING_STARTED.md` | Install, backends (`modal`, SSH, `local`, Colima), first kernel/model, setup troubleshooting |
| `docs/ML_REPO_GUIDE.md`, `docs/ML_REPO_AGENT_PROMPT.md` | Practical workflow for compiling/adapting ML repos and AI-agent adaptation prompts |
| `docs/DISCOVERY_HARNESS.md` | Live compilation stage checklist CLI (`--progress`), compiler-grounded discovery harness (`local`/`nemotron`/`ollama`/`hybrid`), and Gap G55 / `01`–`10` evaluations |
| `docs/MODELS.md`, `docs/KERNELS.md` | Authoritative contracts for PyTorch models and standalone kernel languages/generators |
| `docs/COMMANDS.md` | Every CLI command, flag, and launch spec (checked against the parser by `tools/check_docs.py`) |
| `docs/STATUS.md` | Headline table (printed by `openassembler status`), current results, known gaps and acceptance criteria |
| `docs/ARCHITECTURE.md`, `docs/SM80_NOTES.md` | Compiler/runtime internals and A100 encoding/microarchitectural hardware facts |
| `docs/RESEARCH.md` | Synthesis of experimental campaigns and 82-idea outcome ledger with evidence links |
| `docs/DEVELOPMENT.md` | Contributor setup, automated checks, compiler/claim rules, and Homebrew release automation |

When behavior changes, update the page that owns it in the same change. Do not
add dated per-campaign sections: replace stale statements, and record the
experiment's raw results under `exp/` or `compiler_exp/` instead. When a page and
the source disagree, the source wins; fix the page.

## Publishing updates

Pushing to `main` is the release. The workflow
`.github/workflows/homebrew-formula.yml` then runs `tools/bump_formula.py`, which
points `Formula/openassembler.rb` at the pushed commit, records the source
archive's SHA-256, and bumps `revision` (or takes the new `__version__` from
`openassembler/__init__.py`), and commits that to `main`. Users then get it with
`openassembler update` (Homebrew) and you get it in other checkouts the same way.

To publish by hand (for example if the workflow is disabled):

```sh
python tools/bump_formula.py --commit origin/main
git commit -m "Homebrew formula: publish" -- Formula && git push
```

Bump `__version__` in `openassembler/__init__.py` and `pyproject.toml` for a
user-visible release; otherwise each push only increments the formula revision.
The tap lives in this repository, so installs need the explicit tap URL; a plain
`brew install openassembler` would need acceptance into `homebrew/core`. The
formula does not include `exp/`, `testcases/` or NVIDIA binaries.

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
