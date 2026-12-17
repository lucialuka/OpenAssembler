# CTA traversal and dispatch experiments

This directory retains the research models and source-inclusive tests for A100
GEMM traversal. Production implementations live in
`openassembler/kernels/gemm.py`; this directory is not imported by the compiler.
The [grouped-N dossier](../../docs/research/RESEARCH.md#grouped-n-cta-swizzle)
owns its current integration status, while the files here preserve the exact
historical experiment contracts.

As of November 11, the production selector is backed by the separate
[42-contract production replay](../dispatch_tuning/RESULTS.md), not these
historical manifests. That campaign installs 34 nonbaseline policies and eight
baseline retentions, including Morton8 for the two tall 16384×4096×4096
FP16/BF16 contracts. No grouped-N policy cleared that frozen campaign's
selection rule. Grouped-N remains a legal explicit/tuning option; its earlier
shape-specific win was not a universal result or an automatic dispatch entry.

`cta_swizzle.py` implements three logical traversals:

* `m_fast`: the reference OA launch, with `blockIdx.x` selecting the M tile;
* `morton8`: the existing OA 8×8 Morton traversal;
* `grouped_n8` (and narrower widths): the public CUTLASS grouped-N mapping,
  where a physical X group maps to one M tile and a consecutive group of N
  tiles.

The grouped-N rewrite changes both the CTA coordinate arithmetic and the
required launch grid.  The experiment caller must launch
`grid.x = m_tiles * width` and `grid.y = n_tiles / width`; reusing the current
`m_tiles × n_tiles` grid is invalid.  The rewrite does not change the GEMM
math, shared layout, tensor instruction count or output epilogue.

Run the CPU model and generate the manifest with:

```bash
.venv/bin/python -m pytest -q exp/gemm_dispatch/test_cta_swizzle.py
.venv/bin/python exp/gemm_dispatch/heuristic_manifest.py
```

The generated `shape-alignment-workspace-manifest.json` is a candidate matrix,
not a benchmark result. Its `untested` rows must not inherit results from a
different shape, dtype, alignment or workspace. A dispatch entry requires a
source-inclusive A100 run that verifies full output, canaries, poisoned-input
execution, valid disassembly, register/shared-memory resources and paired
held-out timing against the current OA traversal.

The grouped mapping follows the public CUTLASS implementation in
[`threadblock_swizzle.h`](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/threadblock/threadblock_swizzle.h).

## Historical A100 source-inclusive validation

Run the grouped-N, Morton and m-fast comparison with:

```bash
modal run exp/gemm_dispatch/grouped_n_modal.py --rounds 2 --samples 8
```

The original record is `grouped-n_20261108T062456.797718Z.json`. It covers
1024×4096×1024, 4096×4096×4096 and 16384×4096×4096 in FP16. Every numerical,
canary, graph-replay, disassembly and resource check passed. The tall shape
favored grouped-N and Morton by about 6–7% over OA m-fast; the wide and square
cases did not produce a stable grouped-N win.

Later November 9 held-out and production-path confirmations are linked in the
[canonical dossier](../../docs/research/RESEARCH.md#grouped-n-cta-swizzle).
`measured_dispatch_manifest.json` records exact shape/alignment/workspace
entries from this run. A `validated-experiment-only` status means both timing
repeats beat the recorded OA policy for that exact case. It does not extend to
unmeasured alignment, workspace, dtype or neighboring shapes.
Do not import that status into the current production table; its current
source/body and independent-replay gates are enforced separately in
[`dispatch_tuning`](../dispatch_tuning/README.md).
