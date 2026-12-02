# Native Python model operation reference

Model capture lowers these FX nodes (modules, functionals and tensor methods).
Every operation has a forward kernel, a derivative for training, and a CPU
reference used for verification. Shapes are static per compiled plan; any
positive sizes are accepted up to 2^28 elements per tensor. The linked
contracts define corner cases.

| Operation family | Coverage | Contract details |
|---|---|---|
| Linear and matrix products | `Linear`, `matmul`/`mm`/`bmm` (rank 2–4, batch broadcasting). One register-tiled FP32 GEMM for every shape (no row or batch limits beyond the CUDA grid-z bound of 65,535 batches); optional FP16-RNE operands with FP32 accumulation | [Batch-broadcast contract](../compiler/gaps-model.md), [FP16 batch products](../../exp/attention_half/RESULTS.md) |
| Convolution and pooling | `Conv2d` (NCHW, groups=1, any static stride/padding/dilation, optional bias) as implicit GEMM with split-K weight gradients; `MaxPool2d`/`AvgPool2d` (static kernel/stride/padding; no dilation, `ceil_mode` or returned indices); `AdaptiveAvgPool2d(1)` | [Convolution contract](../compiler/gaps-convolution.md), [CNN example](../../examples/native_cnn/model.py) |
| Activations | ReLU, ReLU6, sigmoid, SiLU, tanh, GELU (`approximate='none'` or `'tanh'`), LeakyReLU, Softplus, Hardtanh, Hardsigmoid, Hardswish; `exp`, `log`, `abs`, `pow` (scalar exponent), `clamp`/`clip`/`clamp_min`/`clamp_max` | [Operator contracts](../compiler/gaps-operators.md) |
| Arithmetic | add/multiply/subtract/divide with broadcast gradients (rank ≤ 8), negation, square, sqrt/rsqrt | [Operator contracts](../compiler/gaps-operators.md), [whole-stack coverage](../compiler/gaps-whole-stack-coverage.md) |
| Reductions and normalization | Static `sum`/`mean` axes; last-axis softmax and affine LayerNorm of any width (warp per row up to 1,024, CTA per row beyond); eval-mode `BatchNorm1d/2d` with running statistics | [Operator contracts](../compiler/gaps-operators.md), [LayerNorm](../research/ideas/cooperative-layernorm.md), [softmax](../research/ideas/cooperative-softmax.md) |
| Shape and layout | Reshape/view/flatten/`unsqueeze`/`squeeze`/`view_as`, `expand`/`expand_as`/`broadcast_to`, rank 2–4 permutation/transpose, concatenation, static chunk/split and basic indexing, `Dropout` in eval mode or with `p=0` | [Model bridge](../research/ideas/native-model-bridge.md), [model semantics](../compiler/model-semantics.md) |
| Embedding and indices | Dense FP32 embedding table with int64 indices; out-of-range indices are detected on the device (NaN rows, error at the next runtime call) without a host synchronization | [Model semantics](../compiler/model-semantics.md) |
| Ragged embedding bags | FP32 sum/mean bags with external 1D int64 indices/offsets, empty bags and dense duplicate-index gradients; direct inference/backward/training (indices and offsets are validated on the host each call, so CUDA-graph replay rejects these plans) | [Ragged contract](../compiler/gaps-ragged.md) |
| Attention | FP32 scaled dot-product attention with Boolean broadcast or causal masking, zero dropout, rank-3/4 shapes, any sequence length | [Model semantics](../compiler/model-semantics.md) |
| Loss and updates | MSE or mean cross-entropy (labels checked on the device); SGD extensions and Adam/AdamW policies | [Optimizers](../compiler/gaps-optimizers.md), [model semantics](../compiler/model-semantics.md), [checkpoints](../compiler/gaps-checkpoints.md) |

Not yet lowered (capture reports the node): training-mode BatchNorm (batch
statistics plus running-stat updates), dropout with `p > 0` in training mode
(needs a device RNG), grouped/depthwise convolution, `EmbeddingBag` and other
ragged (data-dependent shape) inputs, comparisons/`masked_fill`/`where`, and
non-FP32 compute dtypes other than the FP16 matrix mode.

Native execution means OA-owned code: every launched kernel is OA-compiled
SASS. Repeated launch sequences replay as CUDA graphs built by the runtime.

## Other frontends

- **Typed Python kernels:** arrays of f32/i32/u32/i64/u64/bool, supported scalar
  parameters, recognized Python statements and explicit intrinsics. See the
  [Python frontend dossier](../research/ideas/python-kernel-frontend.md) and
  [compiler gap register](../compiler/gap-register.md) for primitive, buffer,
  Boolean and ABI contracts.
- **PTX:** admission is specific to instruction forms, operands and modifiers.
  See the [compiler contracts](../compiler/README.md).
- **CUDA C/C++:** nvcc parses device source and emits PTX; admission then follows
  the same PTX/native backend contracts. See the
  [CUDA frontend dossier](../research/ideas/cuda-cpp-frontend.md).

Use [STATUS.md](../STATUS.md) for the current implementation snapshot. Research
pages can describe candidates that were not integrated; check their integration
status before treating a result as a production feature.
