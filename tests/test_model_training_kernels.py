"""Exact admission boundaries for A100 model matrix and reduction policies."""

import pytest
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_tensor import emit_tensor_recipe, MATH_MODE
from openassembler.modelfront.kernels_training import select_tensor_plan
from openassembler.kernels.gemm import GemmPlan


def spec(*shape):
    return {"shape": list(shape), "dtype": "f32"}


@pytest.mark.parametrize(
    "op,a,b,out",
    [
        ("linear", (128, 128), (256, 128), (128, 256)),
        ("linear", (128, 256), (128, 256), (128, 128)),
        ("linear_dx", (128, 256), (256, 128), (128, 128)),
        ("linear_dw", (128, 256), (128, 128), (256, 128)),
        ("linear", (128, 128), (128, 128), (128, 128)),
    ],
)
def test_measured_half_model_products_choose_small_tiles(op, a, b, out):
    r = emit_tensor_recipe(
        op, [spec(*a), spec(*b)], spec(*out), {"math_mode": MATH_MODE}
    )
    assert r.signature["policy"] == "model_small_grid_tile64"
    stage = next(s for s in r.stages if s.gemm_plan is not None)
    assert stage.gemm_plan.tile == "64x64"
    assert stage.launch["grid"] == [out[0] // 64, out[1] // 64, 1]
    assert stage.launch["smem"] == 32768


def test_small_tile_policy_does_not_override_other_precision_shapes_or_selected_policy():
    for p, d in [
        (GemmPlan(256, 256, 128), {"policy": "baseline"}),
        (GemmPlan(128, 128, 128, "bf16"), {"policy": "baseline"}),
        (GemmPlan(128, 128, 128), {"policy": "pointer_direct"}),
    ]:
        got, decision = select_tensor_plan(p, d)
        assert got == p and decision == d


@pytest.mark.parametrize("shape", [(128, 128), (128, 256), (127, 128), (128, 129), (256, 128), (3, 5)])
def test_bias_gradient_is_one_column_reduction_for_every_shape(shape):
    k = emit_kernel("bias_grad", [spec(*shape)], spec(shape[1]))
    assert k.name.startswith("oa_column_sum_")
    assert k.grid == ((shape[1] + 31) // 32, 1, 1) and k.threads == 256


def test_warp_mse_preserves_scalar_output_and_rejects_invalid_contracts():
    with pytest.raises(ValueError):
        emit_kernel("mse", [spec(128, 128), spec(128, 127)], spec())
    with pytest.raises(ValueError):
        emit_kernel("mse", [spec(128, 128)] * 2, spec(2))
    k = emit_kernel("mse", [spec(128, 128)] * 2, spec())
    assert k.output == () and k.threads == 1024 and k.grid == (1, 1, 1)


def test_mse_schedule_is_saved_only_for_large_mse_outputs():
    from openassembler.modelfront.graph import append_training, capture_model, extract_weights
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.modelfront.reference import CPUReference

    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 65)
    features = torch.randn(257, 3)
    target = torch.randn(257, 65)
    captured = capture_model(model, (features,))
    for plan, expected, absent in (
        (captured, {"mse", "mse_grad"}, {"mse_partials", "mse_finish"}),
        (optimize_plan(captured), {"mse_partials", "mse_finish", "mse_grad"}, {"mse"}),
        (optimize_plan({**captured, "loss": "cross_entropy"}), {"ce_rows", "ce_grad"}, {"mse_partials"}),
    ):
        _, _, kernels = prepare(plan)
        ops = {kernel.op for kernel in kernels.values()}
        assert expected <= ops and not absent & ops

    training = append_training(optimize_plan(captured, reuse_storage=True))
    prepare(training)
    assert [step["kernel"] for step in training["steps"][-2:]] == ["mse_partials", "mse_finish"]
    reference = CPUReference(training, extract_weights(model, training))
    outputs = reference.forward((features, target))
    torch.testing.assert_close(outputs["_oa_loss"].reshape(()), torch.nn.functional.mse_loss(model(features), target))
