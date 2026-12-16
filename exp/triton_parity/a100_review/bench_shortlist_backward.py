"""Profile checked FP32 shortlist forward and gradients at the CUDA graph boundary."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import tempfile

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from exp.triton_parity.a100_review.bench_conv_gradients import compile_launch
from exp.triton_parity.a100_review.bench_selected_linear import graph_replay, spec
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle, emit_kernel
from openassembler.modelfront.kernels_indexing import gather_backward_policy
from openassembler.modelfront.kernels_selected_backward import (
    nonfinite_tile_shape, nonzero_row_shape, selected_gradient_policy,
)
from openassembler.modelfront.kernels_selected_linear import selected_linear_policy
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.runtime import Runtime


# Rows, projection width, feature width, and picks per row.
CASES = ((512, 8192, 512, 16), (128, 8193, 256, 13), (256, 16384, 256, 8),
         (128, 32768, 128, 32), (32, 8192, 128, 4), (256, 7999, 256, 32),
         (512, 4096, 512, 32), (128, 4096, 256, 16), (32, 4096, 128, 4),
         (256, 4095, 256, 32), (256, 2048, 256, 32))
LR = 0.01


def eager_step(features, weight, bias, index, seed):
    import torch

    def project(x, w, b):
        dense = torch.nn.functional.linear(x, w, b)
        return dense.index_select(-1, index) if index.ndim == 1 else dense.gather(-1, index)

    output, gradient = torch.func.vjp(project, features, weight, bias)
    return (output, *gradient(seed))


def benchmark(torch, root, compare_inductor, *, shared=False):
    torch.empty(1, device="cuda")
    driver = Driver()
    stream = torch.cuda.current_stream().cuda_stream
    inductor = torch.compile(eager_step, dynamic=False, fullgraph=True) if compare_inductor else None

    for rows, width, depth, picks in CASES:
        features = torch.randn(rows, depth, device="cuda") / 8
        weight = torch.randn(width, depth, device="cuda") / 8
        bias = torch.randn(width, device="cuda") / 16
        index = torch.randint(width, (picks,) if shared else (rows, picks), device="cuda")
        index[..., 1] = index[..., 0]  # Include one duplicate in every row.
        seed = torch.randn(rows, picks, device="cuda") / 8
        dense_grad = torch.empty(rows, width, device="cuda")
        flags = torch.empty(nonfinite_tile_shape(weight.shape), dtype=torch.bool, device="cuda")
        feature_flags = torch.empty(nonfinite_tile_shape(features.shape), dtype=torch.bool, device="cuda")
        active_rows = torch.empty(nonzero_row_shape(dense_grad.shape), dtype=torch.int64, device="cuda")
        outputs = (torch.empty_like(seed), torch.empty_like(features), torch.empty_like(weight), torch.empty_like(bias))
        status = torch.zeros(1, dtype=torch.int32, pin_memory=True)

        with ExitStack() as resources:
            def describe(tensor):
                return spec(tensor, dtype={torch.int64: "i64", torch.bool: "bool"}.get(tensor.dtype, "f32"))

            def launch(op, inputs, output, attrs=None, *, index_status=False):
                kernel = emit_kernel(op, [describe(tensor) for tensor in inputs], describe(output), attrs)
                arguments = (*inputs, output, status) if index_status else (*inputs, output)
                return compile_launch(root, resources, driver, kernel, arguments, op)

            layout = (rows, picks) if shared else index.shape
            policy = selected_linear_policy(features.shape, weight.shape, layout, shared=shared)
            assert policy is not None
            project = launch("linear_gather", (features, weight, bias, index), outputs[0], policy,
                             index_status=True)
            gather_op = "index_select_backward" if shared else "gather_backward"
            gather_policy = ({"wide_fiber": True} if width >= 4096 else {}) if shared else gather_backward_policy(dense_grad.shape, index.shape, 1)
            previous_policy = dict(gather_policy)
            previous_policy.pop("wide_fiber", None)
            previous = launch(gather_op, (seed, index), dense_grad, {"dim": 1, **previous_policy})
            wide = launch(gather_op, (seed, index), dense_grad, {"dim": 1, "wide_fiber": True})
            dx = launch("linear_dx", (dense_grad, weight), outputs[1])
            scan = launch("nonfinite_tiles", (weight,), flags)
            selected_dx = launch("linear_dx_selected", (dense_grad, weight, index, flags), outputs[1])
            dw = launch("linear_dw", (dense_grad, features), outputs[2])
            feature_scan = launch("nonfinite_tiles", (features,), feature_flags)
            masks = launch("nonzero_rows", (dense_grad,), active_rows)
            selected_dw = launch("linear_dw_selected", (dense_grad, features, active_rows, feature_flags), outputs[2])
            db = launch("bias_grad", (dense_grad,), outputs[3])
            scatter = wide if gather_policy.get("wide_fiber") else previous
            use_dx = selected_gradient_policy("linear_dx", dense_grad.shape, weight.shape, layout)
            use_dw = selected_gradient_policy("linear_dw", dense_grad.shape, features.shape, layout)
            input_gradient = [scan, selected_dx] if use_dx else [dx]
            weight_gradient = [feature_scan, masks, selected_dw] if use_dw else [dw]
            compact_dw = []
            if shared and use_dw:
                packed = torch.empty(rows, picks, device="cuda")
                selected = torch.empty(picks, depth, device="cuda")
                membership = torch.empty(width, 1, dtype=torch.int64, device="cuda")
                nonfinite = torch.empty(depth, dtype=torch.bool, device="cuda")
                compact_dw = [
                    launch("index_select", (dense_grad, index), packed, {"dim": 1}, index_status=True),
                    launch("linear_dw", (packed, features), selected),
                    launch("index_select_mask", (index,), membership, {"wrap_negative": False}),
                    launch("nonfinite_columns", (features,), nonfinite),
                    launch("linear_dw_expand", (selected, membership, nonfinite), outputs[2]),
                ]
                weight_gradient = compact_dw
            graphs = {
                "oa_previous_step": [project, previous, dx, dw, db],
                "oa_input_gradient_step": [project, scatter, *input_gradient, dw, db],
                "oa_compiled_step": [project, scatter, *input_gradient, *weight_gradient, db],
                "oa_previous_gather_backward": [previous], "oa_wide_gather_backward": [wide],
                "oa_selected_forward": [project], "oa_linear_dx": [dx], "oa_linear_dw": [dw], "oa_bias_grad": [db],
                "oa_selected_dx": [scan, selected_dx], "oa_selected_dx_kernel": [selected_dx], "oa_nonfinite_scan": [scan],
                "oa_selected_dw": [feature_scan, masks, selected_dw], "oa_selected_dw_kernel": [selected_dw],
                "oa_nonzero_rows": [masks],
            }
            if compact_dw:
                graphs["oa_compact_dw"] = compact_dw
            runs = {label: graph_replay(driver, resources, launches, stream) for label, launches in graphs.items()}
            controls = {"pytorch": eager_step}
            if inductor is not None:
                controls["inductor"] = inductor
            control_outputs = {}
            for label, fn in controls.items():
                graph, captured = capture(torch, lambda fn=fn: fn(features, weight, bias, index, seed))
                runs[label] = graph.replay
                control_outputs[label] = captured[-1]

            runs["oa_previous_step"]()
            torch.cuda.synchronize()
            baseline = (dense_grad.clone(), *(tensor.clone() for tensor in outputs))
            runs["oa_wide_gather_backward"]()
            runs["oa_selected_dx"]()
            runs["oa_selected_dw"]()
            torch.cuda.synchronize()
            assert torch.equal(dense_grad.view(torch.int32), baseline[0].view(torch.int32))
            assert torch.equal(outputs[1].view(torch.int32), baseline[2].view(torch.int32))
            assert torch.equal(outputs[2].view(torch.int32), baseline[3].view(torch.int32))
            for tensor in (dense_grad, *outputs):
                tensor.fill_(float("nan"))
            runs["oa_compiled_step"]()
            torch.cuda.synchronize()
            checks = {"same_bits_as_previous": all(torch.equal(x.view(torch.int32), y.view(torch.int32))
                                                   for x, y in zip((dense_grad, *outputs), baseline))}
            assert checks["same_bits_as_previous"] and not status.item()
            for label, obtained in control_outputs.items():
                runs[label]()
                torch.cuda.synchronize()
                for expected, actual in zip(obtained, outputs):
                    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=4e-5)
                checks[f"max_abs_vs_{label}"] = [(a - b).abs().max().item() for a, b in zip(obtained, outputs)]
            timings, orders = measure(torch, runs, graph=True)
        if inductor is not None:
            torch.compiler.reset()
        yield {"rows": rows, "width": width, "depth": depth, "picks": picks, "checks": checks,
               "selected_dx": use_dx, "selected_dw": use_dw, "gather_policy": gather_policy,
               "gpu_us": timings, "sample_orders": orders}


def training_step(features, weight, bias, index, target, *, packed=False):
    import torch

    def forward(x, w, b):
        if packed:
            prediction = torch.nn.functional.linear(x, w.index_select(0, index), b.index_select(0, index))
        else:
            dense = torch.nn.functional.linear(x, w, b)
            prediction = dense.index_select(-1, index) if index.ndim == 1 else dense.gather(-1, index)
        return torch.nn.functional.mse_loss(prediction, target), prediction

    (dx, dw, db), (loss, prediction) = torch.func.grad_and_value(forward, (0, 1, 2), has_aux=True)(features, weight, bias)
    weight.add_(dw, alpha=-LR)
    bias.add_(db, alpha=-LR)
    return loss, prediction, dx, dw, db


def profile_native_operators(torch, runtime, graph):
    """Report device time per step after timing the unprofiled replays."""
    replays = 5
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        for _ in range(replays):
            graph.replay()
        torch.cuda.synchronize()
    totals = {}
    for event in profile.events():
        if event.device_type == torch.autograd.DeviceType.CUDA and event.name in runtime.kernels:
            op = runtime.kernels[event.name].op
            totals[op] = totals.get(op, 0.0) + event.device_time_total
    return {op: elapsed / (replays * REPEATS) for op, elapsed in totals.items()}


def benchmark_training(torch, root, compare_inductor, *, shared=False, profile_stages=False,
                       compare_mse=False, compare_dx=False, compare_shortlist_sgd=False, reuse_storage=False):
    class Shortlist(torch.nn.Module):
        def __init__(self, depth, width):
            super().__init__()
            self.project = torch.nn.Linear(depth, width)

        def forward(self, features, index):
            dense = self.project(features)
            return dense.index_select(-1, index) if shared else dense.gather(-1, index)

    controls = {"pytorch": training_step}
    if compare_inductor:
        controls["inductor"] = torch.compile(training_step, dynamic=False, fullgraph=True)
        if shared:
            controls["inductor_packed"] = torch.compile(partial(training_step, packed=True), dynamic=False, fullgraph=True)

    cases = (CASES[0], CASES[1], CASES[4], CASES[6], (128, 4096, 770, 128),
             (512, 4096, 512, 512)) if shared else CASES[:7]
    if compare_dx or compare_shortlist_sgd:
        cases += ((32, 4096, 128, 512),)
    for rows, width, depth, picks in cases:
        model = Shortlist(depth, width)
        features = torch.randn(rows, depth) / 8
        index = torch.randint(width, (picks,) if shared else (rows, picks))
        index[..., 1] = index[..., 0]
        target = torch.randn(rows, picks, device="cuda") / 8
        captured_plan = capture_model(model, (features, index))
        plan = optimize_plan(captured_plan, reuse_storage=reuse_storage)
        weights = extract_weights(model, plan)
        destination = root / f"model-{rows}-{width}-{depth}-{picks}"
        build_bundle(plan, weights, destination, cache=False, sass_listings=False)
        features, index = features.cuda(), index.cuda()

        with ExitStack() as stack:
            runtime = stack.enter_context(Runtime.load(destination))

            def native(engine=runtime):
                step = engine.train_step((features, index), target, LR)
                grads = step["gradients"]
                return (step["loss"], step["prediction"], grads["inputs"]["features"],
                        grads["parameters"]["parameter:project.weight"], grads["parameters"]["parameter:project.bias"])

            expected = native()
            runtime.synchronize()
            native_weights = tuple(runtime.weights[name] for name in ("parameter:project.weight", "parameter:project.bias"))
            calls, master_weights, checks = {}, {}, {}
            for label, fn in controls.items():
                weight, bias = (model.project.weight.detach().cuda(), model.project.bias.detach().cuda())
                master_weights[label] = (weight, bias)

                def call(fn=fn, weight=weight, bias=bias):
                    return fn(features, weight, bias, index, target)

                for actual, reference in zip((*call(), weight, bias), (*expected, *native_weights)):
                    torch.testing.assert_close(actual, reference, atol=4e-5, rtol=3e-4)
                calls[label] = call
                checks[label] = {"first_step": True}

            other_native = None
            if compare_mse or compare_dx or compare_shortlist_sgd:
                if compare_mse:
                    previous_plan = dict(plan)
                    previous_plan.pop("mse_partials_for", None)
                    baseline = "oa_single_block_mse"
                elif compare_shortlist_sgd:
                    previous_plan = dict(plan)
                    previous_plan.pop("shortlist_sgd", None)
                    if reuse_storage:
                        from openassembler.modelfront.optimization import storage_layout

                        previous_plan["storage"] = storage_layout(previous_plan)
                    baseline = "oa_separate_shortlist_sgd"
                else:
                    from unittest.mock import patch

                    with patch("openassembler.modelfront.kernels_selected_backward.packed_shortlist_dx_policy", return_value=False):
                        previous_plan = optimize_plan(captured_plan, reuse_storage=reuse_storage)
                    baseline = "oa_scalar_shortlist_dx"
                previous_path = destination.with_name(destination.name + "-" + baseline)
                build_bundle(previous_plan, weights, previous_path, cache=False, sass_listings=False)
                other_native = stack.enter_context(Runtime.load(previous_path))
                other_step = native(other_native)
                first_bitwise = 1 if compare_mse else 0
                if compare_mse:
                    torch.testing.assert_close(other_step[0], expected[0], atol=0, rtol=2e-6)
                for actual, reference in zip(other_step[first_bitwise:], expected[first_bitwise:]):
                    torch.testing.assert_close(actual.view(torch.int32), reference.view(torch.int32))
                loss_check = "first_loss_within_tolerance" if compare_mse else "first_loss_bitwise"
                checks[baseline] = {loss_check: True, "first_derivatives_bitwise": True}

            runtime._graph_capable = False  # The timing harness captures the same boundary for all engines.
            native_graph, _ = capture(torch, native, runtime)
            captured = {label: capture(torch, call)[0] for label, call in calls.items()}
            runs = {"oa": native_graph.replay, **{label: graph.replay for label, graph in captured.items()}}
            if other_native is not None:
                other_native._graph_capable = False
                old_graph, _ = capture(torch, partial(native, other_native), other_native)
                runs[baseline] = old_graph.replay
            times, orders = measure(torch, runs, graph=True)
            for label, observed in master_weights.items():
                for actual, reference in zip(observed, native_weights):
                    torch.testing.assert_close(actual, reference, atol=4e-5, rtol=3e-4)
                checks[label]["final_weights"] = True
            if other_native is not None:
                for name, value in runtime.weights.items():
                    torch.testing.assert_close(other_native.weights[name].view(torch.int32), value.view(torch.int32))
                checks[baseline]["final_weights_bitwise"] = True
            operators = profile_native_operators(torch, runtime, native_graph) if profile_stages else None
        if compare_inductor:
            torch.compiler.reset()
        row = {"rows": rows, "width": width, "depth": depth, "picks": picks, "checks": checks,
               "gpu_us": times, "sample_orders": orders}
        if operators is not None:
            row["native_operator_gpu_us"] = operators
        yield row


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--sgd", action="store_true", help="Capture the original model and time MSE and the SGD update")
    parser.add_argument("--profile-stages", action="store_true", help="Profile native GPU operators after timing SGD")
    native_baseline = parser.add_mutually_exclusive_group()
    native_baseline.add_argument("--compare-single-block-mse", action="store_true", help="Pair native SGD runs with the original MSE kernel")
    native_baseline.add_argument("--compare-scalar-shortlist-dx", action="store_true", help="Pair native SGD runs with the scalar shortlist derivative")
    native_baseline.add_argument("--compare-separate-shortlist-sgd", action="store_true", help="Pair fused and separate expansion and SGD runs")
    parser.add_argument("--shared-index", action="store_true", help="Use a shared index vector")
    parser.add_argument("--reuse-storage", action="store_true", help="Reuse native training buffers according to their lifetimes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    shared_baseline = args.compare_scalar_shortlist_dx or args.compare_separate_shortlist_sgd
    if (args.profile_stages or args.compare_single_block_mse or shared_baseline or args.reuse_storage) and not args.sgd:
        parser.error("stage profiling, buffer reuse and native training baselines require --sgd")
    if shared_baseline and not args.shared_index:
        parser.error("shortlist baselines require --shared-index")
    torch.manual_seed(14)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "samples": SAMPLES, "repeats": REPEATS, "includes_sgd_update": args.sgd,
              "reuse_storage": args.reuse_storage, "results": []}
    suite = partial(benchmark_training if args.sgd else benchmark, shared=args.shared_index)
    if args.sgd:
        suite = partial(suite, profile_stages=args.profile_stages, compare_mse=args.compare_single_block_mse,
                        compare_dx=args.compare_scalar_shortlist_dx, compare_shortlist_sgd=args.compare_separate_shortlist_sgd,
                        reuse_storage=args.reuse_storage)
    with tempfile.TemporaryDirectory(prefix="oa-shortlist-backward-") as directory:
        for row in suite(torch, Path(directory), args.inductor):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["rows"], row["width"], row["depth"], row["picks"],
                  {name: round(x["median"], 2) for name, x in row["gpu_us"].items()}, flush=True)
