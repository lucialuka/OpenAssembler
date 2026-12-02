"""Small-grid tile policy for FP16 tensor-core model products."""

from dataclasses import replace

MODEL_HALF_TILE64 = frozenset(
    {(128, 128, 128), (128, 256, 128), (128, 128, 256), (256, 128, 128)}
)


def select_tensor_plan(plan, decision):
    if (
        (plan.m, plan.n, plan.k) in MODEL_HALF_TILE64
        and plan.dtype == "f16"
        and plan.tile == "128x128"
        and decision.get("policy") == "baseline"
    ):
        return replace(plan, tile="64x64"), {
            **decision,
            "policy": "model_small_grid_tile64",
            "reason": "exact A100 model contract with complete training admission",
        }
    return plan, decision
