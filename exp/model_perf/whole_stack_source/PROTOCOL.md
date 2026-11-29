# Independent whole-stack diagnostic corpus

Frozen workload design: 28 November 2026. These are six synthetic, source-defined
mini repositories, not third-party applications or a random sample of all ML.
They deliberately span useful application patterns without choosing dimensions,
operators, optimizers or precision to fit OpenAssembler (OA).

| Repository | Original application | Custom operation | Natural stress |
|---|---|---|---|
| residual_regression | Residual tabular regressor, MSE/SGD | Fused residual ReLU and derivative | Irregular batch, dense forward/backward |
| cnn_energy | Two-convolution image regressor, MSE/SGD | Mean squared spatial energy and derivative | NCHW, odd image sizes, reductions |
| gated_forecaster | SwiGLU forecaster, MSE/AdamW | Packed SwiGLU and derivative | Split views, exponential and gating |
| causal_decoder | RMSNorm causal token decoder, CE/AdamW | Affine RMSNorm | Vocabulary 2048/4096, non-power-of-two sequences |
| ragged_recommender | Mean embedding-bag recommender, MSE/AdamW | Ragged mean lookup; float atomic table gradient | Variable bag lengths, duplicate indices |
| geometric_attention | Distance-weighted point aggregation, MSE/SGD | CUDA pairwise squared distance | Irregular points, custom CUDA, pairwise traffic |

The Torch models are ordinary reference programs. Their custom mathematical
functions remain visible and are never replaced with easier operators following
an OA rejection. Both small and standard cases are retained, including failed
ones. No FP16 substitution, hidden shape padding, simplified optimizer, removed
loss, lowered class count or substituted attention semantics is allowed.

## OA-specific requirements and adaptations

1. The separate Python device implementation uses `@kernel`, explicit OA
   scalar/array annotations and thread/block intrinsics. It is a GPU kernel
   language implementation, not arbitrary ordinary Python compilation.
2. A launch adapter supplies exact buffers, argument order, sizes, grid, block
   and stream. OA does not infer host custom-kernel wiring. CUDA uses an ordinary
   `extern "C" __global__` entry and NVCC; no OA arithmetic wrappers are added.
3. Model capture receives a CPU factory and exact example inputs. FP32 storage,
   no TF32, finite inputs and the recorded shapes are common comparison policies.
   These define this experiment, not a requirement imposed on all user programs.
4. A model-policy adapter names the original MSE/CE and SGD/AdamW options. It
   does not change those options to make OA accept the model.
5. Kernel outputs borrow preallocated guarded buffers. Reduction launch blocks
   are explicitly 128 threads for a simple portable shared-memory implementation.
   Triton may select its independent vector/reduction mapping; same-PTX ptxas
   isolates OA's backend on the exact same algorithm.
6. Automatic model compilation and standalone kernel compilation are **separate
   coverage rows**. Kernel success is not whole-application integration. A mixed
   custom-kernel substitution, if measured, must be labeled hybrid and cannot be
   reported as OA-only application execution.

These are the complete intended accommodations. Any additional workaround must
be reported and must not replace the original workload's coverage row.

Post-inspection clarification: the authored Python bag lookup loads int64
indices/offsets, then explicitly narrows them to i32 for address arithmetic.
The frozen bounds fit i32. This is part of this kernel's bounded contract and
must not be claimed as arbitrary 64-bit addressing coverage. The original CUDA
backward keeps int64 offsets; its missing wide contracts are not worked around.

## Gates before timing

- Kernel gate: complete outputs against float64 Torch formulas/autograd (integer
  indices exact), two changing inputs, output poison, unchanged inputs, full
  guard/tail checks; FP32 `rtol=1e-4, atol=1e-5`. Reduction association and
  approximate exp/rsqrt are explicit; no post-failure tolerance relaxation.
- Model gate: three changing-input updates from identical seeded state; full
  predictions, loss, input/parameter gradients, updated parameters and optimizer
  state. Fixed FP32 gate `rtol=2e-4, atol=2e-5`. Parameters/optimizer semantics
  stay unchanged. Each candidate must pass before it gets performance samples.
- Profile the actual OA kernel/native model invocation independently and compare
  every observed compute launch name/count to its ledger. Vendor computations
  in a purported OA-only path fail that gate. CPU checks/transfers remain visible.
- Eager, Inductor/Triton, OA and NVIDIA reference paths use the same seed,
  weights, inputs, loss, optimizer options, math policy and step count within a
  comparison. Profiling and reference calculations stay outside timing.

## Comparator meanings and timing

- **Same-PTX ptxas** is a backend/compiler comparison; reference and OA binaries
  use exactly the PTX emitted from the custom source. Retain OA phase times and
  its full toolchain/container build. Separately time ptxas itself.
- **Direct Triton** is an independent custom-kernel implementation. Record first
  compilation and cached launch separately. Fixed declared configurations are
  used; there is no OA-only tuning or best-of-sweep selection.
- **torch.compile/Inductor** starts from the unchanged complete model. It may
  use Triton and vendor libraries. First-call compile+execution is distinguished
  from steady execution and is not called pure compiler CPU time.
- **Torch eager** is a runtime/application baseline that may use cuBLAS/cuDNN.
  GEMM anchors are separately labeled untuned `torch.mm`/cuBLAS; they are not an
  exhaustive cuBLASLt search or a complete application comparator.
- Per candidate: warmup, then 15 randomized paired samples, repeated work per
  sample, raw values, median/p10/p90/IQR. GPU event and synchronized host wall
  intervals are separate. Small kernels use captured repeated-launch CUDA graphs
  when supported, with capture preparation cost reported. Direct host dispatch
  is also sampled. No failed or unsupported candidate is timed.
- Builds retain first/warm process timings and explicit cache state. Model cache
  hits must be validated. Queue/startup/upload/download/worker time are separated
  when observable; unobservable segments are labeled rather than guessed.
- Speed ratio = named comparator time / OA time; >1 means OA faster. Do not pool
  absolute times from different GPUs, toolkits or workers. Show amortization as
  `build + startup + N * steady_state` under the same measurement boundary.

## Custody and failure policy

Freeze source/config hashes and compiler revision/dirty state before dispatch.
Retain PTX, cubins, disassembly, plans, resource/ownership ledgers, versions,
raw comparisons/timings, failures and the exact transported harness. Cases are
`passed`, `unsupported`, `failed`, `skipped` or `not-run`; no exception becomes a
performance result. Harness repairs may be rerun, preserving the first attempt.
Compiler implementation changes are outside this diagnostic task.
