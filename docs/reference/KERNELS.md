# Compiling standalone kernels

OpenAssembler compiles three kernel languages to SM80 SASS with its own
instruction selection, register allocation, scheduling, and 128-bit encoder:

| Input | How it is compiled |
|---|---|
| PTX (`.ptx`) | Parsed directly (requires `.entry`) |
| Typed Python (`@kernel` functions in `.py` files) | OA's Python frontend emits PTX; the file is parsed statically, never imported or executed |
| CUDA C/C++ (`__global__` in `.cu`, `.cuh`, `.cpp`, `.cc`, `.cxx`, `.c`) | `nvcc --ptx` emits PTX; OA compiles that PTX |

Note on CUDA discovery: `.cuh` files are picked up only if they directly contain `__global__`, whereas `.cu`/`.cpp`/`.cc`/`.cxx`/`.c` sources qualify via direct `__global__` or bounded local header inclusion (up to 128 headers / 8 MiB). Static `compile_commands.json` flags (`-I`, `-D`, SM80) are also honored via `--compile-commands`.

Each frontend compiles a bounded subset. Anything outside it fails with a diagnostic that points
at the source line; there is no fallback to `ptxas`-generated code.

```text
compile examples/vector_add.py --backend local --out-dir output/first-kernel --verify
run output/first-kernel --spec examples/run_spec.json --backend modal
```

`--verify` runs the compiled SASS in OA's emulator and compares it bit for bit
with the PTX interpreter without needing a GPU. `run` launches on a real A100.
The generic verifier gives each untyped pointer argument an independent
sparse address region. It initializes a fixed prefix and compares the final
bytes at every initialized or written word in those regions. This catches
write differences beyond the initialized prefix and keeps large strided
offsets from aliasing unrelated arguments in the test.

The native compiler reconverges live lanes before a supported aligned CTA
barrier when instruction selection emits a guarded branch or exit. This
covers branches introduced by native arithmetic expansion as well as source
branches. [PTX barrier semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

## Typed Python kernels

```python
from openassembler.pyfront import kernel, Array, f32, i32, tid_x, ctaid_x, ntid_x

@kernel
def add(a: Array(f32), b: Array(f32), out: Array(f32), n: i32):
    i = tid_x() + ctaid_x() * ntid_x()
    if i < n:
        out[i] = a[i] + b[i]
```

**Supported**

- Parameters: `Array(f32|i32|u32|i64|u64|bool)`, storage arrays
  `Array(f16|bf16|i8|u8|i16|u16)` (values load as `f32`/`i32`; stores round to nearest
  even like PyTorch, integers wrap), shaped `Buffer`s with checked layouts, and
  `i32`/`u32`/`i64`/`u64`/`f32`/`bool` scalars (`bool` and 8/16-bit values use byte slots).
- Integer and float arithmetic, comparisons (including chains such as
  `0 <= i < n`), bitwise operations, casts, `float()`/`int()`, `min`/`max`/`abs`.
- Conditional expressions (`a if c else b`), tuple assignment (`a, b = b, a`),
  `**` (exact repeated multiplication for constant integer exponents, `** 0.5` is
  `sqrt`, other exponents approximate), `round()`.
- `if`/`elif`/`else`, `and`/`or`/`not` with Python short-circuit semantics,
  `for ... in range(...)` with constant nonzero steps, `while`, `break`,
  `continue`, loop `else`, early returns.
- `sqrt` (correctly rounded); `exp`, `log`, `tanh`, `rsqrt`, `exp2`, `log2`,
  `log10` (GPU approximations); `sin`, `cos`, `tan` (within 2 ulp for $|x| \le 10^5$) and
  `erf` (within 3 ulp); `math.floor`/`ceil`/`trunc` (ints, as in Python), `fabs`, `pow`,
  `isnan`/`isinf`/`isfinite`, `math.pi`/`e`/`tau`/`inf`/`nan` and `float("inf")`.
- `shared_array(TYPE, SIZE)` or `shared_array(TYPE, (ROWS, COLS))` indexed `s[r, c]`,
  and `syncthreads()`; thread-dependent barriers are rejected.
- `atomic_add` (`i32`/`u32`/`f32`), `atomic_max`, `atomic_min`, `atomic_exchange`,
  `atomic_compare_exchange` (32-bit, returning the old value).
- Full-warp `shfl_down`, `shfl_up`, `shfl_xor`, `shfl_idx` on 32-bit values,
  `laneid()`, and grid size `nctaid_x/y/z()`.
- `@device` helpers: pure, typed scalar functions in the same file or a local
  package (`SourceGraph`, capped at 64 files / 8 MiB / depth 32), inlined at each call.
- `Final` numeric and tuple constants, evaluated at compile time, and loops over
  static tuples.
- Thread and block indices: `tid_*`, `ctaid_*`, `ntid_*` for x/y/z.

**Semantics that differ from Python**

- Integers have fixed widths and wrap; floats are FP32. Mixed integer/float
  arithmetic needs an explicit cast.
- `/` always produces FP32. Integer `//` and `%` follow Python's floor and sign
  rules; float `//` and `%` are rejected.
- Integer division by zero follows the GPU's result instead of raising; float
  division by zero gives IEEE Inf/NaN; `int(f32)` truncates and saturates, with
  NaN mapping to `0`.

**Not supported:** classes, arbitrary function or library calls, recursion,
dynamic allocation, containers at runtime, f16/f64 scalar arithmetic, dynamic
`range` steps, and automatic parallelization. Functions using `tid_x()` without
`@kernel`, Numba (`@cuda.jit`), and Triton (`@triton.jit`) kernels are reported
by `inspect` and `compile` (`openassembler init REPO --scaffold-kernels` writes
starter `@kernel` stubs under `oa_kernels/`).

## PTX

PTX containing only scalar code uses the scalar backend; PTX with `ldmatrix`,
`mma.sync`, or `cp.async` uses the restricted tensor backend, whose layout and
synchronization rules are stricter than "contains an MMA".

On SM80, the tensor backend lowers dense
`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` with FP32 accumulators.
Supply four TF32 registers for A, two for B, and four FP32 registers each
for the input and output accumulators. The backend drains between TF32
instructions to preserve dependent results on A100.
[NVIDIA PTX fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-1688)

FP32 `copysign.f32 dst, sign, magnitude` operations copy the sign bit and keep the
remaining bits of the magnitude operand, including signed zero, subnormals, and
NaN payloads.

**Supported**: bare, `.visible`, and `.weak` entries with launch directives
(`.reqntid`, `.maxntid` are enforced at launch); scalar and pointer parameters
including 8/16-bit slots; integer, FP32, and conversion arithmetic, with recorded
ptxas sequences for division, reciprocal, square root, and special cases; 64-bit
`selp` and low-64 `mul`. The 16-bit forms `selp.u16`, `and.b16` and
`setp.ne.s16` keep only the low 16 bits. Global loads/stores at 8/16/32/64 bits and vectors;
shared loads/stores at 8/16/32/64 bits; static per-thread local storage
with 32- or 64-bit PTX offsets and scalar, `.v2` or `.v4` loads/stores
of 32-bit elements;
32-bit global atomics (add, exchange, CAS, max/min, and/or/xor) with GPU
acquire/release and CTA-scope shared atomics; warp shuffles (`idx`, `up`,
`down`, `bfly`, with the lane-valid predicate), `mov.pred` with literal `0`
or `1`, `vote.sync` ballot/any/all,
`bar.warp.sync`, `popc`/`clz`/`brev`; `bar.sync`; dynamic shared memory
(`.extern .shared`); rounding-mode (`.rz/.rm/.rp`), flush-to-zero, and saturating
FP32 arithmetic; 16-bit values: f16/bf16 conversions, s8/u8/s16/u16 widening,
`.f16`/`.f16x2` add/sub/mul/fma, and half-pair packing; direct scalar device
functions (inlined by static specialization, depth ≤ 32, params ≤ 32, ≤ 100,000 statements)
and source libraries passed with `--device-library` (up to 64 files); register and
predicate spilling when allocation runs out.

**Not supported**: f64 arithmetic, aggregate parameters, partial-warp votes,
predicated or dynamic-mask shuffles, general memory-ordering and atomic widths, conversions between generic and
local address spaces and initialized global tables (the precise `sinf`/`cosf` slow
path; use `__sinf`, `--use_fast_math`, or Python `@kernel` `sin`), indirect calls
and a real call ABI (`printf`/`vprintf` is rejected; guard it with `#ifndef OPENASSEMBLER`),
cross-module device linking, `wmma`, and arbitrary tensor/async pipelines.

The native shuffle path accepts unpredicated `shfl.sync.*.b32` with a nonzero
compile-time member mask. Use clamp `0` for `up` and `31` for the other modes.
OpenAssembler emits `WARPSYNC` for that mask before the shuffle. For partial masks,
the PTX reference checks that the mask names the executing live lanes and that
each selected source lane is active. [NVIDIA PTX shuffle semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync)

### Per-thread local memory

`mov.u64 p, local_symbol` zero-extends the stack offset in PTX's local address
space. Address arithmetic retains both 32-bit words. Native `LDL` and `STL`
use the low word for a local-space access. Vector forms lower to scalar
accesses under the original predicate. Loads read every requested lane before
assigning any destinations, so an aliased destination cannot change the base.
Literal vector accesses require a naturally aligned symbol, an aligned offset
and enough declared bytes for the entire vector. Register-based addresses
must respect the same alignment and frame bounds at runtime. Local frames
remain limited to 65,536 bytes per thread.

## CUDA C/C++

`nvcc` parses and optimizes the source (OA does not replace `nvcc`'s C++ frontend);
the resulting PTX must stay within the PTX subset above. The source's directory is
on the include path; add `-I DIR` and `--nvcc-flag=...` as needed. Use
`extern "C"` for predictable entry names or pass the mangled name with `--kernel`.
PyTorch C++ extension `.cu` files (`#include <torch/extension.h>`, `ATen/...`,
`c10/...`, `pybind11/...`, `AT_DISPATCH_*`, `TORCH_CHECK`, `<<<...>>>`,
`PYBIND11_MODULE`) are supported automatically: `cppfront` supplies 14 stub headers
and masks host-only blocks in `#if 0 ... #endif` with `#line` preserved so
`__global__`/`__device__` kernels compile directly and report exact original line
numbers on errors. Host code, CMake projects, and launch sites are not compiled or
rewritten. OpenAssembler defines `OPENASSEMBLER=1` for `nvcc`. `--verify` compares
the SASS with the PTX interpreter bit for bit, except that kernels using
approximate instructions (`.approx`, `div.full`) may differ by a few ulps.

## Launching a kernel

`run` needs to know each kernel's buffers and launch geometry. Simple 1-D
elementwise kernels work with the built-in harness; anything else needs a launch
spec (`--spec launch.json`, draftable with `openassembler spec ... --with-reference`)
naming typed buffers, initialization, arguments in ABI order, grid, block, dynamic
shared memory, and which outputs to compare. See
[COMMANDS.md](COMMANDS.md#describe-an-actual-launch-with---spec).

## Generated kernels

Two production generators produce tuned kernels from an explicit shape contract,
alongside an experimental low-rank research command:

- `gemm`: FP16/BF16 tensor-core `C = A @ B.T` with FP32 accumulation, full tiles
  (M, N multiples of 128 or 64; K a multiple of 128), and optional bias/residual/ReLU
  epilogue. An exact table (`sm80_gemm_dispatch.json`) selects measured tile, pointer,
  address, and CTA-order policies across **44 contracts** (**36** tuned policies and
  **8** baseline retentions); `--autotune local|modal` measures alternatives on your A100.
- `rowwise`: FP32 softmax and population LayerNorm for widths 1–1024 with
  measured warps-per-CTA for **5 contracts** (`sm80_rowwise_dispatch.json`).
- `fastmm`: Research command for low-rank / AlphaTensor / Strassen bilinear
  matrix-multiplication plans (**96** imported schemes in `specs/fastmm/schemes.json.gz`).

All three are described flag by flag in [COMMANDS.md](COMMANDS.md). They do not
automatically replace operations inside model graphs.

## Directory builds

`compile REPO` discovers `.ptx` entries, `__global__` CUDA kernels, and `@kernel`
functions in tracked, non-ignored files, mirrors their paths into `output/`, and
records source hashes, kernels, and resources in `output/manifest.json`. A failed
build writes `compile-error.json`. Directory builds run up to four sources in
parallel (`OPENASSEMBLER_BUILD_JOBS`, capped at 8). A repository that also
contains a model compiles both; see [MODELS.md](MODELS.md).
