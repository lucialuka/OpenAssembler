# Prompt: let an AI agent adapt your ML repository for OpenAssembler

Use this when you want a coding agent (Claude Code, Codex, Cursor, …) to do the adjustments
described in [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md) for you.

## How to use it

1. Open your ML repository in the agent, with a shell available. Install OpenAssembler first
   ([GETTING_STARTED.md](GETTING_STARTED.md)) and run `modal setup` if you use Modal.
2. Make the guide readable to the agent: either copy `ML_REPO_GUIDE.md`, `MODELS.md` and
   `KERNELS.md` into your repository (for example under `docs/openassembler/`), or give the agent
   the path of your OpenAssembler checkout. The prompt tells the agent to read them.
3. Paste the **full prompt** below. Fill in the three `<...>` lines at the top.
4. Review the agent's plan before it edits, and its final report afterwards.

An agent is good at the mechanical parts (finding unsupported operations, rewriting `forward`,
translating a CUDA kernel to a `@kernel`, writing the config and launch specs) and bad at
knowing what you *meant*. The prompt therefore makes it stop and ask whenever a change could
alter your model's numerical behaviour.

## Short prompt (when the agent can already read the guide)

```text
Read docs/ML_REPO_GUIDE.md, then make this repository build with OpenAssembler: write
openassembler.toml, make model.py/create_model() follow the model rules, convert my custom
kernels to @kernel Python (or keep .cu with extern "C"), write launch specs, then run
`inspect`, a `--dry-run`, `compile --verify`, the kernel build and `run` until they pass.
Prefer adding new files over editing existing ones, never change numerical behaviour without
asking, and show me the command output as evidence.
```

## Full prompt

````text
You are adapting an existing ML repository so that OpenAssembler can compile it to NVIDIA A100
machine code and run it. OpenAssembler is installed on this machine (`openassembler --version`).
Work step by step and show evidence; do not claim success without command output.

ABOUT THIS REPOSITORY (fill in)
- Model I want compiled: <file:class or file:function, e.g. src/net.py:Net>
- What I need: <inference only | training with <loss> and <optimizer>>
- Typical input shape(s) and dtype(s) (batch size included): <e.g. [[32, 16]] float32>

STEP 0 - READ THE RULES FIRST
Read completely: docs/ML_REPO_GUIDE.md (or <path to OpenAssembler checkout>/docs/ML_REPO_GUIDE.md),
docs/MODELS.md and docs/KERNELS.md. Look at the three worked examples in testcases/ of the
OpenAssembler checkout (or in the guide) and imitate their layout. The facts you must rely on:
 1. OpenAssembler has two routes. MODEL route: it imports the entry file on a CPU worker, calls a
    factory that returns a CPU float32 torch.nn.Module, records the forward pass with torch.fx at
    FIXED shapes, derives backward/loss/optimizer itself, and generates GPU kernels. KERNEL
    route: hand-written kernels (@kernel Python, __global__ CUDA, .ptx) are compiled separately.
 2. It never compiles or runs my training script, data loaders, schedulers or host code.
 3. Custom kernels cannot be inserted into the model graph. The model's forward must use
    supported PyTorch operations only; custom kernels are compiled and launched independently.
 4. EVERY custom Python kernel must be a TOP-LEVEL function decorated with @kernel, with every
    parameter annotated (Array(f32), i32, f32, ...). A function without the decorator is silently
    ignored. Kernel files are parsed, never imported.
 5. Unsupported things fail loudly with a source line. There is no fallback compiler.

STEP 1 - AUDIT (read-only; do not edit anything yet)
 a. Run: openassembler inspect . --json     and summarise `frontend`, `kernel_candidates`, `other_files`.
 b. Find the model entry, the factory, how it is built, its forward inputs and their shapes/dtypes.
 c. Find the loss and optimizer actually used in training code and their hyper-parameters.
 d. List every operation in forward and every module in __init__. Mark each as SUPPORTED or
    NOT SUPPORTED using the table in the guide (Part 4C/4D). Be specific: file, line, operation.
 e. Find every custom kernel: CUDA extensions (.cu, .cpp, load_inline), Triton kernels, Numba
    kernels, torch.autograd.Function, and the place that calls each. Say for each: translate to
    @kernel / keep as .cu with extern "C" / cannot be supported (why).
 f. List the imports of the model file. Only torch, the standard library and files in this
    repository are allowed (the worker has no numpy or other packages).
 Output the audit as a table plus a short list of risks. Then PROPOSE a plan: the exact files
 you will add or change, and for each change whether it can alter numerical behaviour.
 STOP and wait for my approval of the plan before editing.

STEP 2 - IMPLEMENT (after approval)
Rules:
 - Prefer ADDING files (openassembler.toml, a thin model entry file, kernels/, launch/) over
   editing my existing ones. If you must edit existing code, make the smallest change and explain it.
 - Never change numerical behaviour (math, initialisation, shapes, loss, hyper-parameters)
   without asking me first. If a faithful rewrite is impossible, say so; do not approximate silently.
 - Model entry: create_model() returns a CPU float32 nn.Module with no required arguments (or give
   factory_args/factory_kwargs in the config). Importing the file must have no side effects.
   Input shapes are fixed; put them in the config.
 - openassembler.toml: [model] with entrypoint, factory, input_shapes, and for training: mode,
   loss ("mse" or "cross_entropy"), optimizer ("sgd", "adam", "adamw") with its options,
   learning_rate, steps (3-8), input_dtypes/input_ranges for integer inputs (range = vocabulary size).
   Use build_backend = "modal" unless I said I have an A100 host.
 - Attention: use F.scaled_dot_product_attention (is_causal=True or a Boolean mask). Avoid a bias on
   key projections when training with Adam/AdamW (zero gradient -> noisy verification).
 - Kernels in Python: translate each CUDA/Triton/Numba kernel to a @kernel function following the
   guide's translation table. One function = one thread's work. Allowed: typed scalars/arrays,
   if/for range/while, shared_array + syncthreads (never inside a thread-dependent branch),
   exp/log/tanh/sqrt/rsqrt, int atomics, @device helpers. Not allowed: classes, lists, numpy,
   library calls, float //, variable range step, gridDim. Write the required block size and
   launch geometry in each kernel's docstring.
 - CUDA C kernels: keep them in .cu/.cpp with extern "C"; no host code is compiled.
 - For every kernel you want to run, write launch/<name>.json (buffers, steps with grid/block and
   args in parameter order, compare, reps).
 - .gitignore must contain output/ . Do not put kernels under folders named build, dist or output.

STEP 3 - VALIDATE (loop until green or until you are blocked)
Run, in this order, and paste the key output lines each time:
 1. openassembler inspect . --json                              (frontend=model, all kernels listed)
 2. openassembler cnr . --backend modal --verify --dry-run
 3. ASK ME before the first command that uses the GPU or costs money, then run:
    openassembler compile . --backend modal --verify
    expect: "native model passed: ... N check(s)" and "kernels by ptxas (fallback) 0"
 4. openassembler compile . --frontend native --backend modal --verify --out-dir output/kernels
    expect: "OK: <kernel>: 6 random trials ... bit-exact" for every kernel
 5. openassembler run . --backend modal --verify-application
 6. openassembler run . --out-dir output/kernels --spec launch/<name>.json --backend modal
If a step fails: read the message (it names the file and line), consult guide Part 10, fix the
cause, and re-run from the failing step. If "native model verification failed" gives no detail,
use the show_failures.py snippet from guide Part 10. Stop after 5 fix attempts on the same error
and report what you tried.
Also CPU-check each hand-written kernel's math against a plain-Python/NumPy reference using the
approach at the end of guide Part 9 (no GPU needed). `compile --verify` does NOT prove the kernel
computes what I intended.

STEP 4 - FINAL REPORT
Give me: (1) files added/changed with one line of reason each; (2) a table of every kernel and
its status (compiled by OpenAssembler / kept as .cu / not supported + why); (3) the exact commands
I should run, and the outputs you observed; (4) everything you could NOT make work and why;
(5) any change that could affect numerical behaviour. Do not commit anything unless I ask.
````

## Variations

- **Inference only, no custom kernels:** delete the kernel parts of Steps 1, 2 and 3 (steps 4 and
  6) and remove `mode`, `loss`, `optimizer` from the config.
- **You have your own A100 host:** replace `--backend modal` by `--backend user@host` and tell the
  agent that the host needs Python 3.12+, CUDA 12.8 tools and PyTorch 2.7.1.
- **You only want to know what is wrong:** give the agent Step 0 and Step 1 and ask it to stop
  after the audit.
