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

An agent is good at the mechanical parts (finding unsupported operations, registering your
kernels as custom ops, writing the config, launch specs and their references) and bad at
knowing what you *meant*. The prompt therefore makes it stop and ask whenever a change could
alter your model's numerical behaviour.

## Short prompt (when the agent can already read the guide)

```text
Read docs/ML_REPO_GUIDE.md, then make this repository build with OpenAssembler: write
openassembler.toml, make create_model() follow the model rules, register the kernels my model
calls as custom ops ([[model.custom_ops]] in the toml, so model.py stays as it is), keep .cu
kernels with extern "C" (or translate kernels to @kernel Python when they use unsupported
constructs), write launch specs with NumPy references for standalone kernels, then run
`inspect`, a `--dry-run`, `compile --verify` and `run --spec` until they pass. Prefer adding new
files over editing existing ones, never change numerical behaviour without asking, and show me
the command output as evidence.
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
docs/MODELS.md and docs/KERNELS.md. Look at the worked examples in testcases/ of the
OpenAssembler checkout (04_custom_kernels_in_model shows kernels called from a model) and
imitate their layout. The facts you must rely on:
 1. OpenAssembler has two routes. MODEL route: it imports the entry file on a CPU worker, calls a
    factory that returns a CPU float32 torch.nn.Module, records the forward pass with torch.fx at
    FIXED shapes, derives backward/loss/optimizer itself, and generates GPU kernels. KERNEL
    route: hand-written kernels (@kernel Python, __global__ CUDA, .ptx) are compiled by
    OpenAssembler; `compile REPO` builds both routes at once.
 2. It never compiles or runs my training script, data loaders or host code. A learning-rate
    schedule is described with lr_schedule in [model].
 3. The model CAN call custom kernels: a function or torch.autograd.Function registered with
    openassembler.ops.custom_op or a [[model.custom_ops]] toml entry launches my kernel inside
    the model. Its PyTorch reference is used on the CPU and for verification; gradients come
    from a backward custom op or are derived from the reference (backward="derive").
 4. EVERY custom Python kernel must be a TOP-LEVEL function decorated with @kernel, with every
    parameter annotated (Array(f32), Array(f16), i32, f32, ...). `inspect` warns about functions
    that use tid_x() without @kernel and about Numba/Triton kernels (translate those).
 5. Third-party imports in the model file are installed on the Modal worker automatically.
 6. Unsupported things fail loudly with a source line. There is no fallback compiler.

STEP 1 - AUDIT (read-only; do not edit anything yet)
 a. Run: openassembler inspect . --json     and summarise `frontend`, `kernel_candidates`,
    `other_files` and `warnings`.
 b. Find the model entry, the factory, how it is built, its forward inputs and their shapes/dtypes.
 c. Find the loss, optimizer and learning-rate schedule actually used in training code and their
    hyper-parameters.
 d. List every operation in forward and every module in __init__. Mark each as SUPPORTED or
    NOT SUPPORTED using the table in the guide (Part 4C/4D). Be specific: file, line, operation.
 e. Find every custom kernel: CUDA extensions (.cu, .cpp, load_inline), Triton kernels, Numba
    kernels, torch.autograd.Function, and the place that calls each. For each say: register as
    a custom op (which file:function or class, which kernel file, which args) / translate to
    @kernel / cannot be supported (why). Note whether a CPU PyTorch reference exists for it.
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
   factory_args/factory_kwargs in the config). Importing the file must have no side effects; guard
   imports of compiled CUDA extensions with try/except ImportError.
 - openassembler.toml: [model] with entrypoint, factory, input_shapes, and for training: mode,
   loss ("mse" or "cross_entropy"), optimizer ("sgd", "adam", "adamw") with its options,
   learning_rate, lr_schedule if training uses one, steps (3-8), input_dtypes/input_ranges for
   integer inputs (range = vocabulary size). Use build_backend = "modal" unless I said I have an
   A100 host.
 - Custom kernels the model calls: add one [[model.custom_ops]] entry per function or
   autograd.Function (replace, kernel, args; reference = a CPU PyTorch function when the original
   forward needs the GPU; backward = "derive" unless a backward kernel exists, then register it
   too and point backward at it; zero_outputs = true for kernels that accumulate with atomics).
 - Kernels in Python: one function = one thread's work. Follow the guide's translation table
   (shuffles, atomics incl. float atomic_add, f16/bf16/int8 arrays, math.sin/erf/..., 2-D
   shared_array are available). Write the required block size and launch geometry in each
   kernel's docstring.
 - CUDA C kernels: keep them in .cu/.cpp with extern "C"; no host code is compiled. Guard printf
   with #ifndef OPENASSEMBLER.
 - For every kernel pipeline you want to run on its own, write launch/<name>.json (start from
   `openassembler spec . --kernel K --set ...`) and give it a "reference" function in
   launch/reference.py that computes the expected outputs with NumPy.
 - .gitignore must contain output/ . Do not put kernels under folders named build, dist or output.

STEP 3 - VALIDATE (loop until green or until you are blocked)
Run, in this order, and paste the key output lines each time:
 1. openassembler inspect .                                      (frontend=model, kernels listed, no warnings)
 2. openassembler cnr . --verify --dry-run
 3. ASK ME before the first command that uses the GPU or costs money, then run:
    openassembler compile . --verify
    expect: "native model passed: ... N check(s)", "kernels by ptxas (fallback) 0", and an
    "OK: <kernel>" line for every kernel
 4. openassembler run . --verify-application
 5. openassembler run . --spec launch/<name>.json      expect "matches reference.py:<function>"
If a step fails: read the message (it names the file and line; a failed verification lists the
disagreeing tensors, custom ops first, and output/compile-error.json has all of them), consult
guide Part 10, fix the cause, and re-run from the failing step. Stop after 5 fix attempts on the
same error and report what you tried.

STEP 4 - FINAL REPORT
Give me: (1) files added/changed with one line of reason each; (2) a table of every kernel and
its status (custom op in the model / standalone with a checked spec / not supported + why); (3) the exact commands
I should run, and the outputs you observed; (4) everything you could NOT make work and why;
(5) any change that could affect numerical behaviour. Do not commit anything unless I ask.
````

## Variations

- **Inference only, no custom kernels:** delete the kernel parts of Steps 1, 2 and 3 (step 5)
  and remove `mode`, `loss`, `optimizer` from the config.
- **You have your own A100 host:** replace `--backend modal` by `--backend user@host` and tell the
  agent that the host needs Python 3.12+, CUDA 12.8 tools, PyTorch 2.7.1 and the model's packages.
- **You only want to know what is wrong:** give the agent Step 0 and Step 1 and ask it to stop
  after the audit.
