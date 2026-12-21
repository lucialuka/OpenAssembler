# Live Compilation Stages & Assisted Model Discovery Harness

> [!NOTE]
> Assisted discovery and stage tracking operate strictly in the client/frontend layer before CPU FX capture. They never execute arbitrary repository code during static analysis, never import `exp/` or `compiler_exp/`, remain 100% Python stdlib-only in `openassembler/`, and have **zero impact** on compiled SM80 SASS, cubins, `plan.json`, or CUDA runtime hot paths.

When compiling an arbitrary PyTorch repository without an `openassembler.toml`, two distinct problems arise:

1. **Visibility during compilation:** Model compilation spans repository scanning, configuration/batches, optional assisted discovery, validation, source packing, Modal/SSH/local worker startup, CPU model construction, input dtype/shape preparation, FX capture, native SM80 kernel assembly, custom kernel builds, A100 vs. CPU verification, and bundle publication. Engineers need live progress, elapsed times, and clean fallbacks when piped or in CI.
2. **Reliable non-deterministic recovery:** Single-shot prompting of an ungrounded LLM (`raw_nemotron_legacy`) over truncated raw files hallucinates shapes, drops `i64`/`bool`/policy flags, breaks on prompt injection, and misses custom kernels (`57.1%` incorrect proposals on the G55 benchmark).

OpenAssembler addresses both through a **Visual Compilation Stage Checklist** (`openassembler/ui/progress.py`) and a **Compiler-Grounded Assisted Discovery Harness** (`openassembler/modelfront/discovery_context.py`, `discovery_policy.py`, `discovery_harness.py`).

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

Example TTY output:

```text
╭─ OpenAssembler · Model Compile ────────────────────────────────────────────╮
│ my_repo · modal · A100-40GB                                                │
╰────────────────────────────────────────────────────────────────────────────╯
  ✓ Scanning repository                                                 0.02s
    └─ model frontend · 6 file(s)
  ✓ Reading model configuration & batches                               0.01s
    └─ auto-discovery
  ✓ Discovering model contract                                          0.01s
    └─ needs assisted discovery
  ✓ Assisted model discovery (hybrid)                                   2.35s
    └─ local_ml · 1 round(s) · conf=0.94
  ✓ Validating shapes & numerical policy                                0.01s
    └─ model.py:create_model · [[4, 16]] i64 · training · cross_entropy · adamw
  ✓ Collecting & packing repository sources                             0.03s
  ✓ Starting modal model build worker                                   4.12s
  ✓ Constructing model on CPU                                           0.48s
  ✓ Identifying & preparing typed input tensors                         0.09s
    └─ [[4, 16]] i64
  ⠋ Assembling native SM80 A100 kernels                                  3.4s
    └─ compiling 28 native SM80 kernel(s)
  ○ Verifying A100 execution vs CPU reference
  ○ Packaging model bundle & build report
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━──────────────────   75%  10.5s
```

Short terminals show a bounded live frame followed by one full checklist. Build workers stream real-time stage updates over **local**, **SSH**, and **Modal** transports by emitting compact JSON events prefixed with `@@OA_STAGE@@` via `emit_worker_stage()` in [`openassembler/modelfront/worker.py`](../../openassembler/modelfront/worker.py). `StageTracker.handle_worker_line()` parses these incrementally (while keeping legacy `[openassembler] ...` status lines working) and records per-stage timings in `output/model-build-report.json`.

---

## 2. Compiler-Grounded Discovery Harness Architecture

OpenAssembler owns the stage order. Asking a model to plan the repository would add a network
dependency before the compiler knows whether it needs help. A fixed sequence lets complete TOML,
observed calls, and CLI hints take the short path. It also keeps verification mandatory regardless
of how a candidate was selected.

1. **Identify the model locally.** The AST pass records all candidates. When an independent
   model exists, implicit selection excludes loss modules and composed children. For a unique
   unresolved class, `scaffolding.forward_interface` records required arguments and source lines.
   A required list or a batch dataclass without bound fields is reported before a hosted call.
   When a class exposes only `forward_*` methods, the compiler checks whether an inference
   helper establishes a complete method binding. Explicit entrypoints still select individual classes.
2. **Build candidate contracts locally.** The context compiler resolves constructors, nested
   configuration, typed calls, training settings and custom kernels. It keeps those values on
   the client. A unique typed inference profile can bind the default compile directly.
   For a registry factory, the compiler keeps the key-to-class mapping and uses the key
   at the observed constructor call. A complete direct call takes precedence over classes
   inferred from dimensions alone. Other observed entry points remain eligible.
   Indirect calls such as `evaluate(Net, samples, mask)` contribute possible bindings.
   The local scoring policy uses 20 features for unresolved cases. It abstains below
   confidence 0.62 or margin 0.12 and on missing shapes or unsupported while loops.
3. **Ask one bounded question when needed.** For hosted discovery the client offers at most
   eight distinct, statically valid bindings. The user message is capped at 4,096 ASCII bytes
   including feedback. It contains IDs, short identifiers, tensor shapes and types, and relevant
   input layer dimensions. Raw source, config trees, paths, constructor arguments and compiler
   logs stay local. A missing menu ends discovery without credentials or a provider call.
   A sole binding that matches a resolved direct call goes through CPU preflight without
   requesting a ranking, even with `--discovery-assistant nemotron`.
4. **Check the selection.** Nemotron gets a strict JSON Schema with only `ranked_ids`. The
   client independently requires one JSON object, distinct offered integer IDs, and at most
   three choices. For example, `{"ranked_ids":[2,0]}` asks the compiler to try 2 then 0.
   `{"ranked_ids":[]}` abstains. Fences, commentary, duplicate keys, Booleans, invented IDs
   and extra fields are rejected. The hosted model cannot set compiler actions or change policy.
5. **Verify locally.** A selected contract must pass path and symbol checks, the model schema,
   the parameter budget and CPU preflight. There are up to four local repair passes per binding.
   Failed bindings are removed. Another round receives only the remaining options and fixed
   failure codes. Invalid replies can be retried without echoing their contents. There are at most
   three hosted binding checks across rounds. A memory guard, timeout or missing PyTorch stops
   verification. Cache hits recheck static constraints and the memory budget. CPU preflight
   runs repository code in a subprocess, so use trusted repositories.
6. **Compile and verify.** Successful discovery supplies a contract to the existing FX, native
   code generation and A100 path. Local FX success covers capture. Only `compile --verify`
   checks hardware numerics. When local nvcc is unavailable, `ok_without_nvcc` covers eager
   execution and static CUDA symbols only. Native worker checks still apply.

The hosted request uses temperature zero, disabled thinking and a 96-token reply limit.
A transient HTTP status can cause one transport retry. The model's ranking can still vary
between cold runs. A verified cache hit reuses the selected contract. To use
the same selection on another machine or with an empty cache, point
`compile --model-config FILE.toml` at the previous build’s `inferred-openassembler.toml`.
This works with a separate output directory and leaves the source checkout
unchanged. In a saved-contract smoke test, all 3 A100 comparisons passed
without a model service request. Inspect
`model_discovery.assistance` for `provider_rounds`, `bindings_checked`, `selected_id`,
`repairs`, `gates` and `cache_hit` where applicable. A provider round can include a transport
retry. Failed inspections include `assistance_error_code` and `assistance_metrics`.

### Selecting a Provider Mode

| Mode | Offline? | API key needed? | How it works |
|---|---|---|---|
| `--discovery-assistant local` | **Yes** | No | Calibrated linear/sigmoid policy (`discovery_policy.json`) + Gates 1–3 + micro-repair; fails closed on low confidence, ambiguity, missing shapes, or memory limit |
| `--discovery-assistant ollama` | **Yes** (localhost) | No | Connects directly to the Ollama server at `127.0.0.1:11434` (`OPENASSEMBLER_OLLAMA_MODEL`, default `nemotron-mini:4b`). Validates structured proposals locally (one retry, bypasses HTTP proxies, skipped on `--dry-run`) |
| `--discovery-assistant nemotron` | Uses hosted ranking when needed | `NVIDIA_API_KEY` for hosted calls (env or standalone `.env`, client-only) | Rank compiler-provided bindings with NVIDIA Nemotron (`OPENASSEMBLER_NEMOTRON_MODEL`, default `nvidia/nemotron-3.5-lightning-30b-a3b`); key never uploaded to workers |
| `--discovery-assistant hybrid` | Escalates only when needed | Optional `NVIDIA_API_KEY` | Runs `local` first (`0` API calls when verified); escalates to `nemotron` only if viable bindings remain (`--dry-run` stays offline) |

```bash
# Offline ML/RL policy + 3-gate CPU FX verification (zero network calls)
openassembler cnr my_repo --discovery-assistant local --verify --backend modal

# Local Ollama structured-output assistant (default: nemotron-mini:4b)
ollama pull nemotron-mini:4b
openassembler cnr my_repo --discovery-assistant ollama --verify --backend modal

# Hybrid: local policy first, escalate to Nemotron only on abstention/failure
NVIDIA_API_KEY=... openassembler cnr my_repo --discovery-assistant hybrid --verify --backend modal
```

Store `NVIDIA_API_KEY=...` in your shell or a standalone gitignored `.env` file (`chmod 600 .env`) in the repository or checkout root (`OPENASSEMBLER_ENV_FILE` overrides its path). OpenAssembler reads it strictly on the client without exporting it to worker subprocesses and excludes `.env` from discovery excerpts and uploads.

See [COMMANDS.md](../reference/COMMANDS.md) for all environment variables (`OPENASSEMBLER_DISCOVERY_CACHE`, `OPENASSEMBLER_DISCOVERY_ROUNDS`, `OPENASSEMBLER_PREFLIGHT_MAX_PARAMS`) and [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md#assisted-model-discovery) for day-to-day recipes.

---

## 3. Method 1 Training Methodology (`train_policy.py`)

Method 1 ([`compiler_exp/discovery_harness/train_policy.py`](../../compiler_exp/discovery_harness/train_policy.py)) trains weights in pure stdlib Python (`3.68 s`) over 20 interpretable AST/config features (`FEATURE_NAMES` in [`openassembler/modelfront/discovery_policy.py`](../../openassembler/modelfront/discovery_policy.py)):

- **Disjoint synthetic corpus:** 54 repositories (**38 train**: 29 solvable + 9 negative; **16 validation**: 13 solvable + 3 negative), strictly disjoint from the 21 held-out evaluation repos.
- **Objective:** L2-regularized asymmetric logistic loss combined with contextual-bandit REINFORCE policy gradient under a compiler-grounded reward schedule:
  - `R = +1.0` exact verified recovery, `R = -2.0` incorrect/unverified proposal, `R = +0.5` correct negative/ambiguous abstention, `R = 0.0` conservative abstention on solvable repos.
- **Validation calibration:** Swept thresholds for **0.0% incorrect proposals** (`abstention_threshold = 0.62`, `margin_threshold = 0.12`), yielding **29/29 (100.0%)** train recovery (`0.8816` mean reward), **13/13 (100.0%)** validation recovery (`0.9062` mean reward), and **12/12 (100.0%)** negative abstention.

---

## 4. Measured Benchmark & Empirical Audit Results

> [!IMPORTANT]
> Per [DEVELOPMENT.md](../architecture/DEVELOPMENT.md#rules-for-claims), offline local CPU FX verification, `ok_without_nvcc` CPU eager + static `.cu` checks (macOS without `nvcc`), deterministic simulated LLM profiles (`SimulatedNemotronOracle`), live on-device Ollama runs, and live Modal A100 builds are labeled separately below. See [BENCHMARKS.md](../research/BENCHMARKS.md) for the complete tabular summary.

### Current binding protocol

A [read-only audit](../../compiler_exp/discovery_harness/bindings-audit.json) ran the static
and hybrid paths on cases 06–17. Reproduce with
`python compiler_exp/discovery_harness/audit_bindings.py testcases`. The callback
records requests and would abstain. All 12 cases identified the primary class and made
zero provider requests. Discovery took 49–92 ms per repository. Cases 08, 09 and 10
resolved a static inference contract. The other nine stopped during discovery.

A separate CLI run with the same unchanged checkouts, default repository scope and
no shape, entrypoint, mode or batch hints completed **3/12** full inference builds.
These results cover the primary model's forward and separate native sources. A build
does not compile the surrounding Python application or validate training.

| Cases | Current result |
|---|---|
| 06 | The original constructor has 3.486 billion parameters. FP32 weights alone require 13.0 GiB. The artifact limit is 1,280 MiB, and the model still requires data-dependent expert routing. |
| 07 | [Full BEV fusion inference with two point-cloud lengths](#full-bev-fusion-with-fixed-point-list-lengths) and separately compiled CUDA source |
| 08 | [Verified primary forward and separate native source](#discovering-a-fixed-inference-profile) |
| 09 | [Verified primary forward method and separate native source](#selecting-an-observed-forward-method) |
| 10 | [Verified dataset-derived inference step and separate native source](#discovering-inputs-from-a-fixed-dataset) |
| 11 | [Full inference build with supplied named batches](#full-build-with-named-example-batches) |
| 12 | [Full configured model with example-guarded visible counts](#full-slam-model-with-guarded-visible-counts) and separately compiled rasterizer CUDA source |
| 13 | [Full configured model with named arrays, fixed timestamps, and the original CUDA matrix log](#fixed-timestamps-and-cuda-matrix-logarithm) |
| 14 | [Full placer and native sources built with a fixed netlist](#fixed-topology-circuit-placer). The saved model passed A100 verification. |
| 15 | [Full configured tensor-network inference with native complex SVD](#full-tensor-network-with-native-complex-svd) and separately compiled CUDA source |
| 16 | [Full inference build with supplied synthetic batches](#full-build-with-static-scans-and-runtime-randomness) |
| 17 | [Full inference build with supplied complex64 named batches](#complex64-inference-with-named-batches) |

The independent CUDA smoke test uses
`python -m openassembler compile FILE.cu --frontend native --verify --out-dir DIR`.
For the files under `kernels/`, cases 08–12 and 15–17 passed the generic PTX/SASS checks.
Both kernels in case 12 passed six trials after adding the 16-bit selection and predicate
operations. Cases 13 and 14 produced cubins and reached the emulator step limit.
Case 07's forward kernel passed an explicit A100 test using 35 channels and
three intervals against an independent NumPy pooling reference. Its backward
wrapper launches at least 32 threads and its first warp executes a shuffle
whose mask names only lanes 0–7. That launch has undefined PTX shuffle behavior
for the other lanes, so it has no verified backward result.
Both kernels in case 17 passed
six trials after isolating pointer regions in the generic verifier. The original
checker let large strides in its synthetic inputs reach neighboring argument
buffers. Standalone coverage and model coverage are measured separately.

The original case 12 `se3_exp_map` function also passed three A100 model checks
when called through an external adapter with two synthetic `[15, 6]` twist
batches. Its 66-step plan constructs each transform with ordered writes into
fresh FP32 scratch and a final scalar assignment. The maximum absolute error
was `1.19e-7`. A follow-up adapter passed six A100 comparisons for inverse
4×4 pose transforms and 3×3 camera intrinsics. A separate synthetic inverse
model passed all 15 training checks, and an explicit device launch checked a
singular matrix alongside an invertible matrix.

Another case 12 adapter called the original four-level voxel encoder and six
HexPlane samplers for all 65,536 configured points. The compiler evaluated the
voxel indices as signed int64 and lowered border sampling through weighted
gathers. All 12 output checks passed on a Modal A100-SXM4-40GB, with a maximum
absolute error of `2.57e-9` across two synthetic position batches and three
iterations. The 572-step plan used 135 native SM80 kernels. The build took
67.2 seconds, including 12.1 seconds of assembly and 15.2 seconds to transfer
18.2 MiB. All 34 artifact hashes matched. A separate border-sampling training
build passed 15/15 A100 checks with sample points at, inside, and outside the
clipping boundaries.

The original rasterizer's PyTorch path also compiled for 128 depth-ordered
Gaussians at the configured 256×320 resolution. Its alpha compositing uses an
ordered native cumulative product. The 51-step adapter passed all six RGB and
depth checks on a Modal A100-SXM4-80GB, with a maximum absolute error of
`1.67e-6`. The build took 29.6 seconds and all 13 artifact hashes matched.
A separate training build for two scan axes and repeated zero factors passed
15/15 A100 checks.

A synthetic depth-ordering test checked 65,533 keys and a separate non-last
axis, with ties in both inputs. The native sort reuses the same compare-and-swap
kernel across passes for a given shape and direction. Its 146-step plan used
six native kernels and produced exact indices in all six A100 checks. Native
assembly took 1.5 seconds. All 148 artifact hashes matched.

Explicit A100 launches also verified the original CUDA sources from cases 06,
13 and 14. For case 06, the forward scan and backward gradients matched a
float64 PyTorch recurrence and autograd reference on a 137-token sequence
crossing the 128-token chunk boundary. This launch exercised a partial warp
shuffle in the forward kernel and literal predicate initialization in the
backward kernel. Case 13 used two 8×8 positive-definite matrices, a 16-thread block
per matrix and the repository’s shared-memory size. The forward matrix
logarithms and backward gradients matched independent NumPy references
after fixing native warp reconvergence at CTA barriers. Case 14 used a
six-cell, three-net CSR layout and an 8×8 density grid in each of two
batches. The wirelength, coordinate gradient and density outputs matched
an independent CPU reference. These explicit launches cover the standalone
kernels. The generic verifier still reaches its step limit on some of them.

With explicit named example batches, tensor fields are bound locally before any
provider call. The compiler follows a record into a submodule constructed in
`__init__` when it can prove that the record's fields are read through fixed names.
Case 15 used this path to bind `coupling_adj`, `pauli_coeffs`, `pauli_ops` and
`qubit_noise` from synthetic arrays. A separate synthetic model that delegates
the record to a submodule passed six checks on an A100 80 GB PCIe GPU using two
named batches. The earlier direct-field test used two FP32 fields of the same
shape and a Boolean mask. It passed 6/6 output checks during compilation and
6/6 during saved-bundle replay on a Modal A100-SXM4-40GB.

The unchanged `HardwareAwareHamiltonianTransformer` in case 15 compiled with
all four layers from the fixture configuration. Its 225-step plan passed all
six A100 comparisons over two synthetic named batches, with maximum absolute
error `3.46e-6`. The build took 51.5 seconds and checked all 68 artifact hashes.
The unchanged gate construction also passed three A100 checks with two
synthetic angle batches and a maximum absolute difference of `1.19e-7`.
Complex stacks, diagonal embedding and matrix multiplications lowered to FP32
kernels for the real and imaginary components. A separate FP32 training fixture
passed all 15 checks for non-default diagonal axes, offsets and gradients.

A separate live hybrid smoke test used a synthetic `evaluate(SmallNet, values)` call with
a `[4, 8]` tensor and `Linear(8, 2)`. One hosted Nemotron round and CPU validation took
5.16 seconds in one run. Native Modal A100-SXM4-40GB verification passed 3/3 checks.
This measures a small example. The following historical experiments used an earlier
whole-contract prompt and different fixtures.

A follow-up audit found that hosted ranking could select an unused registry
class with compatible inputs. Both classes passed CPU capture. Resolving the
observed registry factory call locally recovered the production contract and
removed that alternative from the menu. Three held-out direct-call fixtures
passed full contract comparison and CPU preflight in 1.19–1.22 seconds each,
with zero provider requests. A fixture with no shape evidence was rejected.
The registry model then passed all 84 A100 training checks without an API key.
In a separate inference fixture with two indirect bindings, Nemotron selected
the compatible FP32 and Boolean inputs in one request. Discovery and CPU
verification took 2.34 seconds, and the A100 run passed all three checks.
The post-change offline run recovered all 17 solvable contracts and rejected
all four negative fixtures with zero provider requests.

Fixed-shape `torch.randn` stays in the native inference plan as a runtime
operation. In a separate synthetic A100 model with two `[1, 4099]` draws and a
scalar draw, all 16 output checks passed across four calls against the eager
CPU model supplied with the same reference samples. The largest absolute
difference was `2.21e-6`. Saved-bundle replay also passed all 16 checks.

### Full BEV fusion with fixed point-list lengths

The unchanged case 07 `BEVFusionNet` compiled for two frames with six 256×704
cameras each, point clouds of 32,768 and 17,933 points, and the fixture's six
decoder layers. The forward uses `prev_bev=None`. Two synthetic example batches
supplied different images and point values. The model configuration binds the
two point tensors as one positional list.

The device checks the two LiDAR branch conditions and the three selection
counts. In both batches, the model selects 483,808 camera frustum samples,
32,599 points from the first cloud, and 17,764 points from the second. Stable
sorting and ordered accumulation map those features into the BEV grid.
Ordinary repository scope also compiled the separate CUDA file.

The 1,631-step plan used 532 native kernels. The package build took 179.8
seconds, including 71.4 seconds of assembly and 43.5 seconds to transfer
54.5 MiB. All 376 artifact hashes matched. Saved-bundle replay passed 15/15
output checks on a Modal A100-SXM4-80GB with a maximum absolute error of
`3.06e-5`. The explicit configuration resolved the contract locally with
zero provider calls.

### Discovering a fixed inference profile

```bash
python -m openassembler compile testcases/08_se3_protein_diffusion \
  --discovery-assistant hybrid --backend modal --verify --out-dir /tmp/oa-full-08
```

The [shape pass](../../openassembler/modelfront/discovery_profiles.py) follows an observed
constructor through `.to(...).eval()` to a directly called, typed `@torch.inference_mode()`
helper. It reads the first value of an ordered literal or argparse default and follows the
first iteration of a nonempty, statically bounded range. It tracks tensor factories, slices,
`unsqueeze`, normalization, simple arithmetic, `unbind` and `stack`, including one imported
tensor transform. The pass has a 384-visit budget per helper, a depth limit of 12 for tensor
expressions and room for 32 observed profiles. It never calls the helper. A unique binding
can pass the local policy. Incompatible observations remain separate choices for ranking.
Unknown sizes, dtypes or optional arguments stop this path. CLI hints keep their precedence.

The selected profile fixes the first model call at length 96 with five inputs of shapes
`[[1,96,3,3],[1,96,3],[1,96],[1],[1,96]]`. The third input is int64 in `[0,96)` and
the other four are FP32. Only the shapes and dtypes are taken from the call. The verifier
generates synthetic values. The optional argument keeps its default. Later calls that pass
an extra tensor and other sequence lengths would need separate builds. The training script
cannot supply an objective or select just one output for this inference profile.
`model-discovery.json` records the source location in `assistance.input_profile` for
the local selection.

In one fresh-cache Modal A100-SXM4-40GB run, hybrid discovery took 3.47 seconds including
3.44 seconds of CPU validation. There were zero provider calls. The 2,111-step graph used
354 native kernels. Three iterations passed 9/9 output checks with a largest absolute
difference below 7.16 × 10⁻⁷ at `atol=1e-5`, `rtol=1e-4`. Total time was 180.2 seconds,
including 88.8 seconds compiling and verifying the independent CUDA file.
The input profile is static. Other lengths and trained checkpoints remain untested.

### Selecting an observed forward method

For a typed inference helper, the static shape pass can follow one nested helper
call, including captured tensor arguments and finite scalar defaults. It can use
fixed integer dimensions assigned in the observed constructor, literal integer
arrays, and concatenation of equal-shaped tensors. For case 09 this binds
`JointAudioVisualFlowModel.forward_flow` with input shapes
`[[2,512,1536],[2,150,256],[2],[2]]`. The fourth input is int64 with range
`[7,257)` for synthetic examples. The constructor keeps all 12 configured blocks.
CPU FX preflight accepts the observed method without a provider request.

```bash
python -m openassembler compile testcases/09_av_flow_codec \
  --discovery-assistant hybrid --backend modal --verify \
  --build-budget 1200 --out-dir /tmp/oa-full-09
```

The no-hint run used synthetic inputs and the default repository scope. The
1,195-step plan used 180 native kernels. A Modal A100-SXM4-40GB passed all four
output comparisons on each of three iterations (12/12, maximum absolute
difference 6.41 × 10⁻⁷ at `atol=1e-5` and `rtol=1e-4`). The standalone CUDA
unit compiled and passed verification. The published bundle contained 275
hash-checked artifacts. Discovery took 4.21 seconds. The full run took
22 minutes 35.6 seconds under a 1,200-second build budget, including 20 minutes
8.1 seconds transferring the 991.4 MiB ZIP. A previous single-response transfer
timed out after the worker had assembled and verified the graph.

A repeat through the default compiler reused 258 byte-matched weight files,
transferred 1.0 MiB and completed in 100.9 seconds. All 12 model checks, the
standalone CUDA check and all 275 artifact hash checks passed again.

`--forward-method NAME` also selects a public instance method explicitly, with
`--example-batch` or other shape evidence. The compiled plan fixes optional
method defaults and accepts only its flat tensor inputs. Its configuration
preserves the method name for saved-bundle verification. The host integration
loop and calls to other methods are separate application code.

### Discovering inputs from a fixed dataset

The static compiler can bind a repository-local, imported `Dataset` constructor
from the caller’s literal and configuration arguments. The shape pass follows
a fixed sample index, checked tensor-producing expressions, named dictionary
fields, and the caller’s batch dimension and device-only conversions. An
explicit synthetic branch can supply a profile for a dataset that also has a
file-backed path. Discovery does not import the dataset or read the sample
files. File-backed shapes can be provided with `--example-batch`. A public
method such as `step_once` is eligible when its tensor interface and an
observed inference call are both available.

Case 10’s default configuration yields FP32 shapes
`[1,5,32,32,32]`, `[1,1]` and `[1,256,3]`, with int64
`[1,2,2048]` edge indices in `[0,256)`. The static compiler resolves
one contract before any assisted ranking. Competing observed profiles can
still use the bounded assistant. To reproduce the fixed-shape build, run

```bash
python -m openassembler compile testcases/10_pino_fluid_surrogate \
  --backend modal --verify --build-budget 1200 --out-dir /tmp/oa-auto-10
```

The verification run used the same contract with hybrid discovery enabled.
Cold CPU preflight took 3.92 seconds, with zero provider calls. The verified
full build reused that contract. It lowered the unchanged `step_once` method
to 1,772 steps and passed all 3 A100 model comparisons with maximum absolute
difference 8.35 × 10⁻⁷ at `atol=1e-5` and `rtol=1e-4`. The standalone
CUDA source passed as well, and 113 published artifact hashes were verified.
The build took 532.3 seconds, including 453.9 seconds of artifact transfer.
A separate default `inspect --preflight` selected the same method, constructor,
typed inputs and mutation policy. The compiled method computes one step of
the original model. The Python rollout, dataset I/O and training remain outside
the compiled graph.

A repeat through the default command reused 96 byte-matched weight files
from the same output directory. Transfer fell from 488.3 MiB and 453.9 seconds
to 1.1 MiB and 0.19 seconds in these runs. The repeat took 96.2 seconds overall,
including a fresh worker build, all 3 A100 checks, standalone CUDA verification
and validation of 113 published artifact hashes. A fresh output directory
requires the full transfer.

After extending scratch assignments, a default repeat build passed all three
model comparisons and verified the separate CUDA source in 77.3 seconds. It reused
the same 96 weights and checked all 113 artifact hashes.

### Full build with 3D spectral layers

Case 10’s unchanged `HybridFNOMeshNet3D` compiled with all four configured
Fourier blocks. Two external archives supplied the FP32 field, Reynolds
number and mesh positions, and the int64 edge list. Discovery resolved the
primary class and constructor in 0.03 seconds without a provider call.

```bash
python - <<'PY'
import numpy as np

rng = np.random.default_rng(114)
for i in range(2):
    np.savez(
        f"/tmp/oa-pino-{i}.npz",
        input_0=rng.standard_normal((1, 5, 32, 32, 32), dtype=np.float32) * 0.2,
        input_1=np.array([[450 + 200 * i]], dtype=np.float32),
        input_2=rng.random((1, 256, 3), dtype=np.float32),
        input_3=rng.integers(0, 256, (1, 2, 2048), dtype=np.int64),
    )
PY
python -m openassembler compile testcases/10_pino_fluid_surrogate \
  --infer --allow-inplace --example-batch /tmp/oa-pino-0.npz \
  --example-batch /tmp/oa-pino-1.npz --discovery-assistant hybrid \
  --backend modal --verify --build-budget 1200 --out-dir /tmp/oa-full-10
```

The 1,773-step plan used 275 native kernels. Its 127.6 million initialized
model weights account for most of the bundle. On a Modal A100-SXM4-40GB all
3 model comparisons passed at `atol=1e-5`, `rtol=1e-4`, with maximum
absolute difference 1.02 × 10⁻⁶. The separate CUDA source passed standalone
verification and the published bundle validated 113 artifact hashes. Total
build time was 457.7 seconds, including 383.0 seconds to transfer 488.3 MiB.
The run covers forward inference with synthetic batches and initialized weights.

### Full forward build with example inputs

Case 08’s primary class compiled unchanged with its configured eight blocks and
5,858,576 parameters. Two synthetic FP32/int64 input archives fixed the batch and
length at 1 and 64. The 2,111-step plan used 350 native kernels on a Modal A100-SXM4-40GB.
All three output tensors passed on each of three iterations (9/9 checks, largest absolute
difference 7.16 × 10⁻⁷ or less, `atol=1e-5`, `rtol=1e-4`). The first archive was reused
on iteration three. No provider request was needed. This covers inference with initialized
weights. Training, checkpoint loading and the host application remain outside this test.

Reproduce the input archives in a fresh output directory from the checkout root.

```bash
export OA_EXAMPLES="$(mktemp -d)"
python - <<'PYTHON'
import os
from pathlib import Path
import numpy as np
import torch

torch.manual_seed(11)
for i in range(2):
    x = [torch.eye(3).expand(1, 64, 3, 3).contiguous(), torch.randn(1, 64, 3),
         torch.arange(64).view(1, 64), torch.tensor([0.3 + 0.2*i]), torch.ones(1, 64)]
    x[4][0, -1] = 1.0 - i
    np.savez(Path(os.environ["OA_EXAMPLES"]) / f"{i}.npz",
             **{f"input_{j}": t.numpy() for j, t in enumerate(x)})
PYTHON
python -m openassembler compile testcases/08_se3_protein_diffusion \
  --infer --model-only --discovery-assistant hybrid --backend modal --verify \
  --example-batch "$OA_EXAMPLES/0.npz" --example-batch "$OA_EXAMPLES/1.npz" \
  --out-dir "$OA_EXAMPLES/build"
```

`--infer` removes inferred optimizer and training objective settings. Explicit TOML and CLI
selectors keep their precedence. The inference worker skips training kernels even when an
explicit loss remains in the configuration.

Remove `--model-only` to also compile the independent `kernels/fused_ipa_attention.cu`
translation unit. Its compiler-generated PTX needs [64-bit local offsets and vector
accesses](../reference/KERNELS.md#per-thread-local-memory). With this lowering, the
default-scope build passed all 9 output checks and produced 287 hash-checked artifacts.
The standalone kernel separately passed six generic PTX interpreter versus SASS emulator
trials. The A100 checks exercise the captured model. They do not establish that the
application would dispatch the standalone extension or that both implementations agree.
In one Modal run 88.6 seconds of the 184.2-second build went to the standalone file.

### Full build with named example batches

Case 11's `DualCurvatureTemporalKGForecaster` compiled with the unchanged
configuration and all 71,807,364 initialized parameters. Use `--infer` and
repeat `--example-batch` with NPZ archives containing the following named fields.
The default scope includes the original standalone CUDA unit.

| Array names | Shapes | Type |
|---|---|---|
| `batch.delta_t` | `[1]` | FP32 |
| `batch.dst`, `batch.rel`, `batch.src` | `[1]` | int64 |
| `batch.nbr_dt` | `[1,32]` | FP32 |
| `batch.nbr_mask` | `[1,32]` | bool |
| `batch.nbr_nodes`, `batch.nbr_rels` | `[1,32]` | int64 |
| `batch.neg_dst` | `[1,64]` | int64 |

One batch used 32 valid neighbors and the other used 11. IDs and time
intervals varied between them. The 1,020-step native plan passed all seven
output comparisons on each of three iterations, for 21/21 checks on the
Modal A100-SXM4-40GB at `atol=1e-5` and `rtol=1e-4`. No provider call was made. The standalone CUDA source
also passed its interpreter checks. The complete build took 394.8 seconds
including 309.6 seconds of artifact transfer. The initialized inference
graph uses [scalar model state and hyperbolic operators](../reference/MODELS.md).
The streaming application and checkpoint data remain outside this build.

### Full SLAM model with guarded visible counts

The unchanged case 12 `DynamicVoxelGaussianSLAM` compiled using the fixture's
configuration and two synthetic RGB-D and IMU batches with different poses
and timestamps. The original forward processes three keyframes at 256×320.
CPU capture observed 65,536, 65,531, and 65,529 visible Gaussians at the three
keyframes in both batches. The native model recomputes the masks and their
ordered indices for each invocation. The build used the original CPU rasterizer
branch and compiled the separate CUDA source in ordinary repository scope.

The 2,638-step model used 531 native SM80 kernels. The package build took
199.7 seconds, including 41.9 seconds of assembly and 16.7 seconds to transfer
25.2 MiB. All 196 artifact hashes matched. Saved-bundle replay passed 27/27
output checks on a Modal A100-SXM4-40GB with a maximum absolute error of
`3.88e-7`. Another A100 run changed the visible count by moving the camera and
the runtime reported the expected device-side shape error. The explicit model
configuration and named arrays resolved the contract locally with zero provider calls.

### Fixed timestamps and CUDA matrix logarithm

Case 13's unchanged `RiemannianEEGfNIRSBCIDecoder` uses three runtime FP32 arrays
`batch.eeg` `[1,64,1000]`, `batch.eeg_cov` `[1,64,64]`, and `batch.fnirs`
`[1,2,36,40]`. The inference contract uses the checked-in constructor config and
pins `fnirs_times` to the 40 FP32 values of `torch.linspace(0.0, 4.0, 40)` from the
repository's inference setup using `record_constants`. It sets
`prepare = "auto_cpu_fp32"` for the QR-initialized weight layout and
`cpu_device_branches = true` for the CPU reference. The compiler specializes the RK4 time
calculations and lowers the original 40 recurrent updates. The model also uses
compile-time paired indices for its upper-triangular features.

The original CUDA wrapper supplies the launch geometry. Two scratch regions hold
the eigenvectors and eigenvalues during the inference kernel launch.

```toml
[[model.custom_ops]]
replace = "kernels/triton_morlet_conv.py:spd_logm"
kernel = "kernels/spd_logm_eigh.cu:batched_spd_logm_fwd_kernel"
grid = "a.shape[0]"
block = "min(128, 2 * a.shape[1])"
smem = "8 * a.shape[1] ** 2"
workspaces = ["a.shape", "(a.shape[0], a.shape[1])"]
args = ["a", "out", "work0", "work1", "a.shape[0]", "a.shape[1]", "6"]
backward = "none"
```

The 2,142-step graph compiled locally to 416 native SM80 kernels and one custom
kernel. On two configured 32×32 covariances, the compiled SASS's matrix log,
eigenvalues and eigenvector orthogonality matched an independent NumPy reference.
The largest error in the matrix log was `1.55e-6`. The original recurrent branch
also matched its PyTorch output on two synthetic batches in CPU plan replay.
The `--model-only --verify` build passed all 15 output checks and the isolated
matrix-log check on a Modal A100-SXM4-40GB. The largest absolute error was
`5.49e-6` at the default tolerances. The build took 85.1 seconds end to end,
including 35.7 seconds of native assembly and 5.0 seconds to transfer 9.8 MiB.
All 220 published artifact hashes matched. No hosted discovery call was made.
The repository-scope build also emitted both standalone CUDA entries and
published 225 checksummed artifacts in 78.2 seconds. Verifying that saved bundle
with `run --verify` passed all 15 model output checks again on the A100.

### Fourier U-Net with complex weights

The original case 14 `SpectralFourierUNet2D` compiled with its configured 64
channels and 64×64 grids. The plan packs the `[128,128,8,8]` complex64 filter
bank into FP32 real–imaginary pairs and keeps both components in the saved
weights. It lowers the real two-dimensional Fourier transforms and replaces
the low-frequency region of the cloned spectrum before the inverse transform.

The 141-step plan used 97 native SM80 kernels. A Modal A100-SXM4-80GB passed all
three output checks using two synthetic density grids. The largest absolute
error was `4.62e-7`. The build took 42.4 seconds, including 10.8 seconds of native
assembly and 6.5 seconds to transfer 9.1 MiB. All 33 artifact hashes matched.
The saved bundle passed the same three checks on an A100-SXM4-40GB during replay.

### Fixed-topology circuit placer

Case 14's complete `HypergraphDiffusionCircuitPlacer` compiles with its three
configured hypergraph layers and 64×64 density grid. The test used the original
dataset's synthetic validation fallback with 257 cells, 359 nets and 1,457
pins. A pinned contract fixes `num_graphs`, `net_ptr`, `net_pins` and
`cell_batch_idx`. Each archive supplies `batch.cell_feats`, `batch.cell_sizes`,
`batch.net_weights`, `arg.noisy_xy` and `arg.t_step`. The two batches use the same
topology with different coordinates and diffusion times.

The model uses the original CPU-reference bilinear density path. Its four
scatter additions lower to ordered native accumulations. The record's fixed
graph IDs let the compiler resolve the per-graph mask to a static selection.
CPU plan execution matched all eager outputs on both batches within `6.86e-7`
absolute error. The 411-step plan and both standalone CUDA entries compiled
in the repository-scope build. It published 84 artifacts in 191.8 seconds,
including 21.1 seconds of model assembly and 18.4 seconds of artifact transfer.
All 84 artifact hashes matched. Replay on a Modal A100-SXM4-40GB passed all 15
output checks with a largest absolute error of `1.44e-6` at the default
tolerances. The build used initialized weights and made zero provider calls.

### Full tensor network with native complex SVD

The unchanged case 15 `QuantumTensorNetworkVQECompiler` compiled for 12 qubits,
64 Hamiltonian terms, six circuit layers, and bond dimension 16. Two synthetic
named batches supplied Hamiltonian terms, topology, and noise tensors. The
native graph executes 33 complex 32×32 SVDs, then evaluates the expectation
values and entropy. The package uses the original PyTorch contraction path
and compiles the separate bond-contraction CUDA source in repository scope.

The 12,623-step model used 216 native SM80 kernels. The package build took
119.9 seconds, including 16.5 seconds of assembly. All 79 artifact hashes
matched. Saved-bundle replay passed 18/18 output checks on an NVIDIA A100
80GB PCIe with a maximum absolute error of `3.31e-6`. The explicit configuration
and named arrays resolved the contract locally with zero provider calls.

A separate A100 run passed 12/12 checks of singular values, reconstruction,
and both orthonormal bases for 32×32 complex matrices. The batches covered
dense, rank-deficient, zero, and repeated-spectrum inputs.

### Full build with static scans and runtime randomness

Case 16’s configured `HierarchicalLOBStochasticController` compiled with the
original 128-step input scan and 16-step stochastic rollout. Two synthetic
archives supplied `batch.event_dt_ms` and `batch.event_types` at `[1, 128]`,
`batch.init_inventory` at `[1]`, `batch.lob_state` at `[1, 128, 20, 4]`, and
`batch.signed_vol` at `[1, 128]`. Event types used int64 values from `[0, 6)`.
The other fields used FP32. The external contract used the checked-in YAML
constructor configuration and set `allow_inplace = true` and
`cpu_device_branches = true` for the original CPU reference branches. The
bundle includes the repository’s separately compiled CUDA source.

The compiler proved that the scan’s indexed assignments covered one full axis
of fresh scratch before the first read. It emitted a stack and kept normal
draws in the runtime plan. No provider request was made. The 2,243-step plan
passed 15/15 output checks across three iterations on a Modal A100-SXM4-40GB.
The maximum absolute error was `1.79e-7`. Both standalone CUDA kernels passed
their generic checks. The build took 192.0 seconds, including 145.9 seconds for
native assembly and 2.08 seconds to transfer 4.0 MiB. All 97 artifact hashes
matched. The verification used initialized weights and synthetic inputs.

The same model also passed with the original CUDA time scan bound directly
to `lob_hawkes_scan` in the external contract. The grid and argument order
come from the repository's launch wrapper.

```toml
[[model.custom_ops]]
replace = "kernels/sde_milstein_triton.py:lob_hawkes_scan"
kernel = "kernels/lob_event_scan.cu:lob_hawkes_scan_fwd_kernel"
block = 256
grid = "(x.shape[0] * x.shape[2] + 255) // 256"
args = ["x", "dt", "beta", "out", "x.shape[0]", "x.shape[1]", "x.shape[2]"]
backward = "none"
```

The compiler binds that anonymous-namespace entry by its unique source name.
The model plan drops from 2,243 steps to 1,091. On the A100, all 15 model output
checks and the isolated 20,480-element custom-op check passed, with a maximum
absolute error of `7.16e-7` across the checks. Both standalone CUDA kernels
passed their generic checks. Native assembly fell from 145.9 to 38.4 seconds.
The first build with the custom binding took 189.5 seconds end to end, including
26.2 seconds to transfer 2.4 MiB. Recompiling the scan through two separate
`nvcc` invocations produced identical custom-op PTX. The rebuilt cubin's
instruction bytes and kernel launch metadata matched the A100-tested cubin.

### Complex64 inference with named batches

The unchanged primary class in case 17 compiled with its configured 128×128
tiles and 462,108 initialized model parameters. The contract used
`cpu_device_branches = true` to select the PyTorch reference branch at its
optional CUDA extension dispatch. Non-last-axis softmax, bilinear sampling
and paired FP32 arithmetic lowered to native kernels. The two synthetic
archives provide these exact fields in the model’s record input.

| NPZ key | Shape | NumPy dtype |
|---|---|---|
| `batch.dem_geo` | `[1,4,128,128]` | `float32` |
| `batch.hsi` | `[1,64,128,128]` | `float32` |
| `batch.optical_valid` | `[1]` | `bool` |
| `batch.sar_complex` | `[1,2,128,128]` | `complex64` |
| `batch.wavelengths_nm` | `[1,64]` | `float32` |

The external TOML selected
`models/architecture.py:CrossSensorEarthFoundationModel`, using the repository’s
`configs/default.yaml` mapping as the single constructor argument. It recorded
the sorted field names, exact input shapes, input dtypes and inference policy.

```bash
python -m openassembler compile testcases/17_hyperspectral_sar_earth_foundation \
  --model-config /tmp/oa-case17.toml --backend modal --verify \
  --example-batch /tmp/oa-case17-0.npz --example-batch /tmp/oa-case17-1.npz \
  --out-dir /tmp/oa-case17
```

The 1,045-step graph used 266 native kernels. On a Modal A100-SXM4-40GB all
5 outputs passed on each of 3 iterations, with maximum absolute component
difference 1.28 × 10⁻⁵ at `atol=1e-5` and `rtol=1e-4`. The full build
took 119.8 seconds and validated 66 published artifact hashes. Its separate
CUDA forward and backward kernels each passed six generic PTX/SASS trials.
An earlier model-only build took 73.0 seconds. A saved-bundle run of that
build passed 15/15 checks with the same batches.

### Component builds

When the full application has a dynamic input or an unsupported operator, select a class
explicitly to test a smaller graph. Supply its own input shapes or an example batch.
For example, run this command from the OpenAssembler checkout with a configured Modal account.

```bash
python -m openassembler compile testcases/07_bev_fusion_autonomous \
  --entrypoint models/bev_fusion_net.py:CameraFPNStream \
  --input-shapes '[[1,2,3,32,32]]' --model-only --discovery-assistant hybrid \
  --backend modal --verify --out-dir /tmp/oa-camera
```

The default build includes standalone repository kernels. `--model-only` skips that step and
records the scope in `model.json` and `model-build-report.json`. Use a dedicated output
directory per component. The compiler lowers every operation in the selected graph,
including required custom operators. The earlier case 07 camera run measured that
component in isolation.

The static pass follows a single direct local helper such as `train(yaml.safe_load(f))`
to the observed parent constructor. When input shapes are supplied, an observed dictionary
can bind the parent or provide scalar arguments to an explicitly selected child.
The pass handles direct assignments, tuple unpacking and repeated constructors in a
`ModuleList`. Conflicting child signatures, runtime arguments and loop-dependent widths
require explicit constructor values. The parent training objective, optimizer and output
selectors stay with the parent. A selected child uses inference unless overridden.
Selecting a class constructs a fresh instance. It does not extract trained parent weights.

These four unchanged sources used synthetic FP32 inputs, three inference iterations and
the same `--model-only --discovery-assistant hybrid --backend modal --verify` options.
Deterministic discovery handled all four without a provider request. Each check compares
one output tensor with the CPU reference on an A100-SXM4-40GB.

| Case | Entrypoint under the case directory | Input shapes | Plan steps | Passed checks |
|---|---|---|---:|---:|
| 06 | `models/hybrid_mamba_moe.py:RMSNorm` | `[[1,4,2048]]` | 12 | 3/3 |
| 07 | `models/bev_fusion_net.py:CameraFPNStream` | `[[1,2,3,32,32]]` | 49 | 6/6 |
| 08 | `models/se3_diffusion_net.py:TriangleMultiplicativeUpdate` | `[[1,4,4,128],[1,4,4]]` | 39 | 3/3 |
| 09 | `models/av_flow_transformer.py:DualStreamMMDiTBlock` | `[[1,4,768],[1,4,768],[1,768]]` | 99 | 6/6 |

Case 09 uses static `unbind` to separate query, key and value. Native lowering selects
one slice per output and removes the selected axis. Local forward and gradient tests cover
both APIs, negative dimensions, scalars and storage reuse.

Case 10 used a separate typed input test on the original
`models/hybrid_fno_meshnet.py:MeshMessagePassingLayer`. The configured width was 96.
The 77-step native plan passed 3/3 output checks on a Modal A100 with three generated
batches containing repeated destinations and self-edges. The graph reads each batch's
indices at execution time. The following commands reproduce the test.

```bash
python - <<'PYTHON'
import numpy as np
rng = np.random.default_rng(10)
edges = np.array([[[0,1,2,1,0],[1,1,3,0,2]], [[3,0,2,0,1],[2,2,0,3,1]]], dtype=np.int64)
for i in range(3):
    np.savez(f"/tmp/mesh{i}.npz",
             input_0=rng.standard_normal((2,4,96), dtype=np.float32),
             input_1=rng.standard_normal((2,4,3), dtype=np.float32),
             input_2=(edges+i)%4)
PYTHON
python -m openassembler compile testcases/10_pino_fluid_surrogate \
  --entrypoint models/hybrid_fno_meshnet.py:MeshMessagePassingLayer \
  --example-batch /tmp/mesh0.npz --example-batch /tmp/mesh1.npz --example-batch /tmp/mesh2.npz \
  --allow-inplace --model-only --discovery-assistant hybrid \
  --backend modal --verify --out-dir /tmp/oa-mesh
```

With `--allow-inplace`, capture tracks fresh zero tensors during tracing and replaces a
single indexed accumulation with a functional sum before shape propagation. Each output
has one writer. The kernel checks the full int64 destination on the device, and the
derivative selects the gradient at each destination. Updates to model state, inputs,
nonzero initializers and repeated mutations remain unsupported.

Cases 11, 13 and 17 passed local CPU FX preflight for the temporal block, SPD projection
(with `--prepare auto_cpu_fp32` to make the QR-initialized matrix contiguous) and
wavelength encoder, respectively. The five GPU component results and three local
capture results leave the whole-model counts above unchanged.

### 4A. Held-Out 21-Repository Gap G55 Ablation ([`compiler_exp/discovery_harness/README.md`](../../compiler_exp/discovery_harness/README.md))

Corpus: `17` solvable repositories (`5` real `testcases/01..05` without `openassembler.toml` + `12` complex multi-file repos where deterministic `discover_model` recovers `0/12`) plus `4` negative/ambiguous/security Group C cases.

| Configuration | Evidence scope | Solvable recovery | Full-contract exact | Custom-op P / R | Incorrect proposals | Group C rejections | Repair / CEGIS lift | Median / P95 time | API calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_baseline` | Real static AST + CPU FX | 1/17 (5.9%) | 1/17 (5.9%) | 0% / 0% | 0/21 (0.0%) | 4/4 (100%) | 0.0% | 2.5 / 14.6 ms | 0 |
| `raw_nemotron_legacy` | Simulated LLM (6 KB, 7-field, no FX) | 5/17 (29.4%) | 1/17 (5.9%) | 0% / 0% | 12/21 (57.1%) | 1/4 (25%) | 0.0% | 0.35 / 1.17 ms\* | 20 |
| `local_ml_cegis` (`local`, initial) | **Real offline ML + real CPU FX** | 15/17 (88.2%) | 15/17 (88.2%) | 100% / 66.7% | **0/21 (0.0%)** | **4/4 (100%)** | 0.0% | 2068.0 / 3011.4 ms (cache: **3.78 ms**) | **0** |
| `nemotron_harness_cegis` (`nemotron`) | Simulated LLM + real CPU FX CEGIS | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4 (100%)** | **+41.2% (7/17)** | 2297.3 / 6028.9 ms\* | 27 |
| `hybrid_local_plus_nemotron` (`hybrid`) | Real offline ML + simulated LLM + real CPU FX | **17/17 (100.0%)** | **17/17 (100.0%)** | **100% / 100%** | **0/21 (0.0%)** | **4/4 (100%)** | +5.9% (1/17) | 2126.9 / 3434.6 ms\* | **10 (-63%)** |

- **Security Gate 1 probe:** **4/4 (100.0%)** injection/traversal probes blocked (`build_backend="ssh"`, `host`, `../etc/passwd`, `../../escape.cu`).
- **Discovery cache latency:** Warm cache hits in `local_ml_cegis` median **3.78 ms** (`547×` faster than cold subprocess preflight).
- **Updated `local` recovery (`17/17`):** Following nested dataclass default resolution (`cfg.data.batch_size`) and isolated helper tracing for models sharing a function name with typed `@kernel` functions, the same offline policy and thresholds recovered **17/17** solvable contracts, accepted **0/21** incorrect proposals, and rejected **4/4** negative cases, with both newly recovered repositories passing Modal A100 training and replay (`60` checks per phase on nested config; `73` build / `72` replay checks on typed kernel).

### 4B. On-Device Ollama `nemotron-mini:4b` Benchmarks ([`exp/model_discovery/README.md`](../../exp/model_discovery/README.md))

- **7-case Apple Silicon Ollama `nemotron-mini:4b` suite (5 resolvable + 2 abstentions):**
  - Static baseline: `3/5` exact contract + capture, `2/2` abstentions.
  - Single-pass Ollama: `3/5` exact contract + capture, `0/2` abstentions.
  - Harness + Ollama (`--discovery-assistant ollama`): **`5/5` exact contract + capture** (`4.34 s` late-batch, `6.19 s` registry factory with 1 repair), **`2/2` abstentions** (`< 0.06 s`), with two recovered fixtures verified end-to-end on Modal `A100-SXM4-40GB`.
- **21-repository live local comparison:** On the full 21-repo corpus under the same local `nemotron-mini:4b` weights, the experimental compiler-verified harness accepted `0` incorrect contracts (vs. `13` on raw structured-output Ollama), while the offline-first configuration made `10` model calls and recovered the same `17` contracts as `local` alone ([`compiler_exp/discovery_harness/README.md`](../../compiler_exp/discovery_harness/README.md#live-on-device-nemotron-on-all-21-repositories)).

### 4C. Read-Only Empirical Audit Across ML Repositories `01`–`10`

Audited across all 10 repositories in `testcases/` (`01`–`05` tested on temporary copies with `openassembler.toml` removed; complex repos `06`–`10` audited strictly read-only in [`testcases-01-10-audit.json`](../../compiler_exp/discovery_harness/testcases-01-10-audit.json)). Note: `testcases/06`–`10` audit snapshots predate the later landing of static FP32 `torch.einsum` ([`MODELS.md`](../reference/MODELS.md#einstein-summation)); complex dtype contractions and dynamic graph constructs remain open.

| Repo | Det. (no TOML) | Local harness | CUDA pairs | Automated & diagnosed behavior | Remaining open model-capture items |
|---|---|---|---:|---|---|
| `01_tabular_residual_regressor` | PASS | **PASS** (FX `ok`) | — | Static + harness both recover `model.py:create_model`, `[[32, 16]] f32`, `mse`, `sgd` | — |
| `02_cnn_image_classifier` | — | **PASS** (FX `ok`) | — | Recovers `[[8, 3, 16, 16]] f32`, `cross_entropy`, `adamw` | — |
| `03_tiny_causal_lm` | — | **PASS** (FX `ok`) | — | Recovers `[[4, 16]] i64 [0, 64)`, `cross_entropy`, `adamw` (`0.9, 0.95`) | — |
| `04_custom_kernels_in_model` | — | **PASS** (`ok_without_nvcc`) | — | Recovers `swiglu -> kernels/swiglu.cu:swiglu` custom op (`ok_without_nvcc` on macOS) | — |
| `05_layers_and_masks` | — | **PASS** (FX `ok`) | — | Recovers `[[4, 3, 16], [4, 8, 16]]` `["f32", "bool"]` | — |
| `06_hybrid_mamba_moe_lm` | — | **Guarded** (`memory_budget_exceeded`) | **1/1** (`selective_scan_op.py` ↔ `fused_selective_scan.cu`) | Isolates `HybridMambaMoELM` (filters `HybridMoELoss`), binds YAML `cfg["model"]`, unwraps `FSDP`, blocks `~2.92B`-param laptop OOM before Gate 3 subprocess, separates 2 `infer.py` `host_notices` from 5 model blockers, warns missing `extern "C"` | `topk`, `nonzero`, `index_add_`, DataLoader stream shapes; `nvcc` `extern "C"` linkage |
| `07_bev_fusion_autonomous` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`bev_pool_op.py` ↔ `bev_pool_v2.cu`, fwd+bwd) | Isolates `BEVFusionNet` with nested `cfg` + `image_size: [256, 704]`, pairs CUDA extension despite headers, separates `infer.py`/`losses/` `host_notices` (`2`) from `10` model blockers | `List[torch.Tensor]` input, `grid_sample`, `TransformerDecoder`, `nonzero`, `argsort`, `index_add_`, runtime `.any()` branch |
| `08_se3_protein_diffusion` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`ipa_op.py` ↔ `fused_ipa_attention.cu`) | Isolates `SE3ProteinDiffusionNet` with `cfg["model"]`, pairs guarded `fused_ipa_attention_cuda`, moves `7` `train.py`/`losses/` notices to `host_notices` | Dynamic DataLoader shapes, `torch.cdist`, non-`extern "C"` CUDA kernel |
| `09_av_flow_codec` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`rvq_op.py` ↔ `fused_rvq_lookup.cu`) | Isolates `JointAudioVisualFlowModel`, upgrades preflight `0 -> 5` blockers (missing `forward()` for `forward_flow`, `cdist`/`bincount`/`.any()`/`.is_cuda`), surfaces `ADAM_ZERO_GRAD_BIAS_TRAP` | Missing `forward()` wrapper, `torch.cdist`, `torch.bincount`, EMA buffer / runtime `.any()` |
| `10_pino_fluid_surrogate` | — | **Safe abstain** (`missing_shape_evidence`) | **1/1** (`spectral_conv_op.py` ↔ `fused_spectral_conv3d.cu`) | Isolates `HybridFNOMeshNet3D`, upgrades preflight `2 -> 13` model blockers while moving `10` `losses/` FFT lines into `host_notices`, pairs CUDA extension | `nn.Conv3d`, `torch.fft.{rfftn,irfftn}`, complex tensors, `grid_sample`, `index_add_` |
