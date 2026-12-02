# Ragged embedding bags

## Summary

OA captures `nn.EmbeddingBag` and `torch.nn.functional.embedding_bag` with
sum/mean reduction and emits FP32 forward and dense first-order table gradients.
This admits the original ragged recommender from the
[independent whole-stack diagnosis](../../tests/whole_stack_tests/report.md).

## Status

Implemented and validated on A100/SM80, December 1, 2026. The experiment preserves
the original models, both scales and the original numerical tolerances. This is
a bounded extension of the model route; the 51-gap program remains incomplete.

## Supported contract

- Contiguous FP32 table `[vocabulary, width]`, positive fixed dimensions.
- Contiguous external int64 indices `[tokens]` and offsets `[offset_count]`.
  The token count and number of bags must be positive. Individual bags may be
  empty, including leading, interior and trailing bags.
- Module and functional forms, including positional/keyword functional options,
  with `mode="sum"` or `mode="mean"` and Boolean `include_last_offset`.
- Offsets start at zero, are nondecreasing and lie in `[0, tokens]`.
  With a terminal offset, it must equal the full token count. Otherwise the
  implicit final offset is the token count. No trailing tokens are ignored.
- Indices lie in `[0, vocabulary)`. Complete int64 values are checked on the host
  before allocation/native launches on every forward. The existing tensor
  element limit remains 16,777,216; conversion to bounded internal counters
  happens only after checking these full values.
- Empty sum/mean bags return zero. Duplicate indices contribute once per
  occurrence to a dense table gradient. Integer inputs have no derivative.
  Shared table uses accumulate through the existing graph rules.
- Exact captured shapes, finite FP32 arithmetic and finite FP32 intermediates;
  OA-owned direct inference, first-order backward and native loss/optimizer
  training. Matrix precision policies retain their separate contracts.

Plan loading derives the index/offset obligations from executable forward steps
and rejects missing or forged domain annotations. Offset changes are permitted
between completed invocations when their shapes and validated bounds agree.

## Example

```python
import torch

class Bags(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.EmbeddingBag(7, 5, mode="mean",
                                           include_last_offset=True)

    def forward(self, indices, offsets):
        return self.table(indices, offsets)

model = Bags()
indices = torch.tensor([1, 1, 6], dtype=torch.int64)
offsets = torch.tensor([0, 0, 2, 3], dtype=torch.int64)
# Output shape [3, 5]; bag zero is zero, bag one is table row 1.
```

Supply this model and these CPU example tensors to the normal model capture API.
The [native model workflow](../getting-started/first-model.md) describes compilation
and device execution.

## Limitations

Two-dimensional fixed-length bag input, empty index tensors, max reduction,
padding indices, sparse/frequency-scaled gradients, `max_norm` and per-sample
weights remain unsupported. Indexed input validation synchronizes with the host;
indexed CUDA-graph training replay remains unsupported.

The deterministic gradient kernel scans tokens for each dense output element,
using a binary search of bag offsets only for matching indices. It completely
writes the output, including unused rows, and accumulates in token order.
Its work scales with vocabulary × width × token count. Efficient general sparse
aggregation remains G30 work. This correctness experiment establishes no new
performance ratio.

The independent report's original CUDA backward has separate scalar conversion,
wide unary and FP32 atomic admission gaps. The subsequent
[CUDA backward cycle](gaps-cuda-ragged.md) implements those four concrete forms
and validates the unchanged original CUDA/PTX. The model lowering preserves int64
external tensors and uses its own deterministic native derivative.

## Implementation and validation

[Capture/autodiff](../../openassembler/modelfront/graph.py),
[kernel and input contract](../../openassembler/modelfront/kernels_ragged.py),
[plan validation](../../openassembler/modelfront/kernels.py),
[runtime checks](../../openassembler/modelfront/runtime.py) and
[regressions](../../tests/test_model_ragged.py) contain the production change.
Production imports no experiment modules.

The [research record](../../compiler_exp/ragged_embedding/README.md) follows gap,
candidate, independent validation and promotion. Both unchanged recommender
scales pass three A100 updates: full predictions/loss, every dense parameter
gradient, parameters and both AdamW moments. Four supplementary bag cases add
sum/mean, both offset spellings, empty bags, duplicates and a width of 35.
There are 140 full tensor/state checks, two independent profiler audits and
96 PTX/normal/poisoned native numerical checks with complete guards and input
immutability. The candidate model regression suite passes 819 tests, including
71 focused bag cases. The retained source/native-code audit binds the promoted
modules to the hardware run.
