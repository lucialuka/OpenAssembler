# Prompt: let an AI agent build and adapt your ML repository for OpenAssembler

Use this when you want a coding agent (Claude Code, Codex, Cursor, …) to run preflight, compile,
and—only where needed—adapt your repository as described in [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md).

## How to use it

1. Open your ML repository in the agent, with a shell available. Install OpenAssembler first
   ([GETTING_STARTED.md](GETTING_STARTED.md)) and run `modal setup` if you use Modal.
2. Make the guide readable to the agent: either copy `ML_REPO_GUIDE.md`, `MODELS.md` and
   `KERNELS.md` into your repository (for example under `docs/openassembler/`), or give the agent
   the path of your OpenAssembler checkout. The prompt tells the agent to read them.
3. Paste the **full prompt** below. Fill in the optional `<...>` lines at the top (or leave them
   as "auto-detect" to test zero-config discovery first).
4. Review the agent's plan before it edits anything, and its final report afterwards.

An agent is good at the mechanical parts (running `inspect --preflight`, interpreting traps or
blockers, wiring `[[model.custom_ops]]`, translating Triton/Numba stubs, writing launch specs and
references) and bad at knowing what you *meant*. The prompt therefore makes it try the unmodified
repository first and stop to ask whenever a change could alter your model's numerical behaviour.

## Short prompt (when the agent can already read the guide)

```text
Read docs/ML_REPO_GUIDE.md, then get this repository building and running with OpenAssembler with
as few edits as possible: first run `openassembler inspect . --preflight --json` and
`openassembler cnr . --verify --dry-run` on the unmodified repo. Do NOT rewrite supported idioms
(nn.MultiheadAttention, GQA, F.pad, training Dropout, inplace=True, tuple/dict outputs,
dataclass/SimpleNamespace configs, 3-D cross-entropy with ignore_index/label_smoothing, or PyTorch
extension .cu files). Only run `openassembler init` (or `init --scaffold-kernels` for Triton/Numba),
add `[[model.custom_ops]]`, or edit code when preflight or compile reports a real blocker or
ambiguity. Write launch specs (`spec --with-reference`) for standalone kernels, then run
`compile --verify`, `run --verify-application`, and `run --spec` until they pass. Never change
numerical behaviour without asking, and show me the command output as evidence.
```

## Full prompt

````text
You are compiling an existing ML repository with OpenAssembler to NVIDIA A100 machine code and
verifying it, making as few changes to the repository as possible. OpenAssembler is installed on
this machine (`openassembler --version`). Work step by step and show evidence; do not claim
success without command output.

ABOUT THIS REPOSITORY (fill in, or write "auto-detect")
- Model I want compiled: <auto-detect | file:class or file:function, e.g. src/net.py:Net>
- What I need: <auto-detect from train.py | inference only | training with <loss> and <optimizer>>
- Typical input shape(s) and dtype(s) (batch size included): <auto-detect | e.g. [[32, 16]] float32>

STEP 0 - READ THE RULES FIRST
Read completely: docs/ML_REPO_GUIDE.md (or <path to OpenAssembler checkout>/docs/ML_REPO_GUIDE.md),
docs/MODELS.md and docs/KERNELS.md. Look at the worked examples in testcases/ and the zero-config
corpus in compiler_exp/repo_adaptation/corpus/. Key facts:
 1. Zero-TOML happy path first: OpenAssembler statically scans unmodified repos (including
    `train.py`, `DataLoader`/`TensorDataset`/custom `Dataset`/dict batches, and `clip_grad_norm_`)
    to infer model entrypoint/factory, dataclass/SimpleNamespace configs (`factory_config`),
    input shapes/dtypes/ranges, mode, loss (`ignore_index`, `label_smoothing`), optimizer,
    `lr_schedule`, `clip_grad_norm`, `output_key`/`output_index`, `dropout = "rng"`,
    `allow_inplace = true`, `prepare = "auto_cpu_fp32"`, and `autograd_functions`. Successful zero-config builds save
    `output/inferred-openassembler.toml` without modifying the repo; partial `openassembler.toml`
    files auto-complete missing fields without overwriting explicit keys, and one-off CLI flags
    (`--train`/`--infer`, `--loss`, `--optimizer`, `--lr`, `--steps`, `--clip-grad-norm`,
    `--dropout`, `--allow-inplace`, `--prepare`, `--autograd-functions`) work without editing files.
 2. OpenAssembler has two routes compiled together by `compile REPO`:
    - MODEL route: CPU meta-backed FX capture at fixed shapes, native autodiff/loss/optimizer,
      A100 SASS codegen. Supports nn.MultiheadAttention, SDPA with `enable_gqa=True`, nn.RMSNorm,
      F.pad, tril/triu, stack, repeat/repeat_interleave, arange/ones/zeros/full, bool/i64 buffers,
      `dropout = "rng"` (Philox-4x32-10), `allow_inplace = true`, 3-D cross-entropy with
      `ignore_index`/`label_smoothing`, and tuple/dict outputs.
    - KERNEL route: typed Python `@kernel`, CUDA C/C++ `__global__` (including PyTorch C++
      extension `.cu` files whose `#include <torch/extension.h>` / `AT_DISPATCH_*` / `<<<...>>>` /
      `PYBIND11_MODULE` host blocks are isolated automatically with `#line` preserved), and `.ptx`.
 3. The model CAN call custom kernels: a function, class method (`file.py:Class.method`), or
    `torch.autograd.Function` registered with `openassembler.ops.custom_op` or `[[model.custom_ops]]`
    (single- or multi-output, with backward kernels or `backward="derive"`).
 4. Third-party imports are installed on Modal automatically; optional `try/except ImportError`
    blocks and GPU-only packages (triton, numba, flash_attn, etc.) are skipped automatically.
 5. Unsupported things fail loudly with a source line. There is no fallback compiler.

STEP 1 - PREFLIGHT & AUDIT (read-only; do not edit anything yet)
 a. Run: openassembler inspect . --preflight --json
    Summarise:
    - `frontend` and `ready_for_capture_or_compilation`
    - `preflight.scaffolding` (inferred entrypoint/factory, shapes/dtypes/ranges, mode/loss/optimizer/
      lr_schedule, factory_config, dropout/inplace/output selectors)
    - `preflight.info` (e.g. PyTorch C++ extension `.cu` files handled automatically)
    - `preflight.warnings` (including `ADAM_ZERO_GRAD_BIAS_TRAP`, unregistered `autograd.Function`,
      `Dropout(p>0)`, `inplace=True`, foreign Triton/Numba kernels)
    - `preflight.blockers` and `preflight.fx_preflight` (if `torch` is installed locally)
    - `kernel_candidates` and `other_files`
 b. Run: openassembler cnr . --verify --dry-run
    Check whether the unmodified repository already plans cleanly with zero edits.
 c. Only if preflight or dry-run reports blockers, warnings, ambiguity, or unwired custom kernels,
    inspect those specific files/lines and classify each item as:
    - ZERO-EDIT (already handled automatically)
    - CONFIG OVERRIDE (needs `openassembler init` / `openassembler.toml` field or CLI flag)
    - CUSTOM OP / KERNEL STUB (needs `[[model.custom_ops]]` or `init --scaffold-kernels` translation)
    - SOURCE EDIT (real blocker like data-dependent `if`/`while` or unsupported op — note whether
      it can alter numerical behaviour)
 Output a concise audit table plus a minimal plan (which may be "zero edits: run compile --verify
 directly"). STOP and wait for my approval before editing or running paid GPU commands.

STEP 2 - MINIMAL ADAPTATION (only what the approved plan needs)
Rules:
 - Prefer ZERO source edits first; then config overrides (`openassembler init` or a minimal
   `openassembler.toml`); edit existing Python/CUDA files only for genuine blockers.
 - Never change numerical behaviour (math, initialisation, shapes, loss, hyper-parameters, or
   removing `bias=True` for `ADAM_ZERO_GRAD_BIAS_TRAP`) without asking me first.
 - Do NOT rewrite already-supported PyTorch idioms (MHA, GQA, F.pad, Dropout, inplace=True,
   tuple/dict outputs, dataclass configs, 3-D CE with ignore_index/label_smoothing) or strip
   PyTorch host wrappers from `.cu` files.
 - If `openassembler.toml` is needed, start from `openassembler init . --dry-run` / `openassembler init .`
   and adjust only what differs (e.g. `steps`, `dropout = "rng"`, `allow_inplace = true`,
   `prepare = "auto_cpu_fp32"`, `autograd_functions = "differentiate"`, `[[model.custom_ops]]`).
 - For Triton (`@triton.jit`) or Numba (`@cuda.jit`) kernels, run
   `openassembler init . --scaffold-kernels` to emit starter `@kernel` files under `oa_kernels/`
   (existing files are never overwritten), then implement the thread math following guide 6A.
 - For standalone kernel pipelines you want checked on the A100, draft the spec and reference with
   `openassembler spec . --kernel K --set ... --with-reference -o launch/<name>.json` and complete
   the NumPy reference in `launch/reference.py`.
 - Ensure `.gitignore` contains `output/`. Do not put kernels under `build`, `dist`, or `output`.

STEP 3 - VALIDATE (loop until green or blocked)
Run in this order and paste the key output lines each time:
 1. openassembler inspect . --preflight
 2. openassembler cnr . --backend modal --verify --dry-run
 3. ASK ME before the first command that uses the GPU or costs money, then run:
    openassembler compile . --backend modal --verify
    Expect: "native model passed: ... N check(s)", "kernels by ptxas (fallback): 0", and an
    "OK: <kernel>" line for every compiled kernel.
 4. openassembler run . --backend modal --verify-application
 5. (If standalone specs exist) openassembler run . --backend modal --spec launch/<name>.json
    Expect: "matches reference.py:<function>".
If a step fails: read the error (it names the file and line; failed model verification prints
disagreeing tensors, custom ops first, with hints and saves `output/compile-error.json`), consult
guide Part 10, fix the root cause, and re-run from the failing step. Stop after 5 fix attempts on
the same error and report what you tried.

STEP 4 - FINAL REPORT
Give me: (1) whether the repo worked zero-edit or which minimal files were added/changed and why;
(2) preflight findings (`ADAM_ZERO_GRAD_BIAS_TRAP`, isolated PyTorch `.cu` files, custom ops,
standalone kernels and their statuses); (3) the exact commands I should run and the outputs you
observed (plus whether `output/inferred-openassembler.toml` was generated); (4) anything that
could NOT be compiled and why; (5) any change that could affect numerical behaviour. Do not commit
anything unless I ask.
````

## Variations

- **Zero-edit trial first:** leave all three `ABOUT THIS REPOSITORY` lines as `auto-detect` and
  ask the agent to stop after Step 1 (`inspect --preflight` + `--dry-run`) before touching any file.
- **You have your own A100 host:** replace `--backend modal` by `--backend user@host` and tell the
  agent that the host needs Python 3.12+, CUDA 12.8+ tools, compatible PyTorch and the model's packages.
- **Inference only, no custom kernels:** skip standalone kernel specs (Step 3.5) and keep
  `mode = "inference"`.
