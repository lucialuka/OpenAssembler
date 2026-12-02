# FP32 model convolution

CLI examples below run inside the shell started with `openassembler`; enter
commands such as `compile`, `run` and `cnr` without repeating the executable name.
Homebrew, Python, Modal and SSH setup commands run in your regular terminal.

`nn.Conv2d`, `torch.conv2d` and `torch.nn.functional.conv2d` now compile through
CPU FX capture, native graph lowering, first-order autodiff and OA execution on
SM80/A100. The runnable CNN example combines two convolutions, ReLU, sigmoid,
spatial mean and a linear head. Its public CLI build and saved training replay
pass independent PyTorch checks. [CNN example](../../examples/native_cnn/model.py)

## Supported contract

Inputs use contiguous positive-shape FP32 NCHW storage. Weights use OIHW and an
optional FP32 bias has one element per output channel. Groups must equal one.
Stride and dilation accept positive static integers or integer pairs. Padding
accepts nonnegative static integers or pairs with zero padding mode. Shapes,
channel counts and output dimensions must agree exactly. String padding,
nonzero padding modes, grouped/depthwise and transposed convolutions remain
unsupported.

Forward computes cross-correlation as an implicit GEMM: the register-tiled
FP32 GEMM of `kernels_general.py` reads its B operand through a gather
(`kernels_conv.py`) that maps a reduction index to (channel, kernel row,
kernel column) and an output column to (batch, output pixel), zero-filling
padding taps. The input gradient is the same GEMM over the transposed weight
and a stride-aware gather of the output gradient. The weight gradient reduces
over batch × output pixels; when that reduction is long relative to the number
of output tiles it is split across `splits` CTA slices that write partial
results, which a deterministic `sum_to` then adds in a fixed order. Bias
gradients use the parallel NCHW reduction. No atomics are used, so results are
deterministic. Convolution uses FP32 under both model math modes.

Finite-input/intermediate semantics, the 2^28-element tensor bound, exact
shapes and contiguous storage rules apply. Gathered indices must fit 32-bit
unsigned arithmetic, including padded coordinates. Max/average pooling and
eval-mode BatchNorm are covered separately (see the
[operator reference](../reference/supported-operators.md)); Tensor Core
convolution, training-mode BatchNorm, AMP and dynamic shapes require further
work.

## Use it

From the repository root, with a configured A100 backend, run

```sh
cnr examples/native_cnn --backend modal --verify
```

The example runs three SGD updates with full output, loss, input-gradient,
parameter-gradient and updated-parameter checks. Its static input shape is
`[2, 2, 8, 8]`. The model configuration also works with the existing local and
SSH backends. [Example configuration](../../examples/native_cnn/openassembler.toml)

## Research and validation

The original rejection and exact frontend snapshots establish the starting gap.
The candidate uses direct convolution with explicit bounds and separate
multiply/add operations, then receives independent CPU and hardware validation.
Experiments and reproduction scripts live in the convolution dossier.
[Research record](../../compiler_exp/gap_closure/conv2d/README.md)

The offline gate passes 144 complete tensor executions against PyTorch at all
four optimization levels through PTX, normal SASS emulation and poisoned SASS
emulation. Rectangular kernels, batch size two, stride, padding, dilation,
unchanged inputs and guards are covered. The model regression selection passes
645 tests, including 21 convolution tests.

A100-SXM4-40GB validation passes 80 full forward/gradient comparisons across nine
isolated convolution configurations and one composed CNN, with changed inputs,
poisoned workspaces and allocation guards. Ten profiler checks confirm expected
OA launches. Public CLI compilation and saved replay each pass 45 checks across
three SGD updates. Tolerances are `rtol=4e-5`, `atol=5e-6`. The maximum absolute
error in the 80 direct comparisons is `4.76837158203125e-7`.
[Hardware report](../../compiler_exp/gap_closure/conv2d/hardware-20261126T082735Z.json)

The independent audit rechecks retained full tensors, source identities, both CLI
reports and 142 exact native outputs across eleven bundles. The audit records
current compiler inputs and checks their stability throughout regeneration.
Concurrent work changed the allocator, policy proof references and the separate
FP16 tensor scheduling module. All eleven audited plans use FP32.
Current native regeneration verifies the exact executed convolution/CNN words,
while policy selections must match the retained hardware payload.
[Validation record](../../compiler_exp/gap_closure/conv2d/validation.json)

Implementation belongs to the graph capture/autodiff route, convolution kernel
emitter and CPU reference. The emitter validates saved-plan contracts before
native code generation. [Graph](../../openassembler/modelfront/graph.py),
[kernels](../../openassembler/modelfront/kernels_conv.py),
[regressions](../../tests/test_model_conv2d.py)
