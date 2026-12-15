"""A100 timings for native BF16 matrix operands and FP32 results."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import statistics
import tempfile

from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle, tensor_recipes
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.precision import BF16_MATH
from openassembler.modelfront.reference import CPUReference
from openassembler.modelfront.runtime import Runtime


SAMPLES = 9
REPEATS = 8
LINEAR = ((512, 4096, 1024), (512, 1024, 4096), (1024, 1408, 512), (257, 513, 129))
MODELS = ("residual_regression", "causal_decoder", "llama_mini_lm", "vit_encoder")


def capture(torch, call, runtime=None):
    """Time the same CUDA graph replay boundary for every operator candidate."""
    call()
    torch.cuda.synchronize()
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    if runtime is not None:
        original = runtime._stream, runtime._stream_id
        runtime._stream, runtime._stream_id = stream, stream.cuda_stream
    try:
        with torch.cuda.graph(graph, stream=stream):
            outputs = [call() for _ in range(REPEATS)]
    finally:
        if runtime is not None:
            runtime._stream, runtime._stream_id = original
    return graph, outputs


def measure(torch, calls, *, graph=False):
    rng = random.Random(43)
    raw, orders = {name: [] for name in calls}, []
    for _ in range(SAMPLES):
        order = list(calls)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(1 if graph else REPEATS):
                calls[name]()
            end.record()
            end.synchronize()
            raw[name].append(start.elapsed_time(end) * 1000 / REPEATS)
    return {name: {"median": statistics.median(samples), "raw": samples} for name, samples in raw.items()}, orders


def compare(torch, actual, expected):
    actual = actual.detach().cpu()
    mismatches = (~torch.isclose(actual, expected, rtol=3e-4, atol=4e-5)).sum().item()
    return {"mismatches": mismatches, "max_abs": (actual - expected).abs().max().item(),
            "elements": expected.numel()}


def matrix_checks(torch, plan, weights, runtime, reference):
    """Distinguish matrix code generation from rounding of upstream drift."""
    isolated = CPUReference(plan, weights)
    results = []
    for step in plan["steps"]:
        if step["kernel"] not in ("linear", "bmm"):
            continue
        actual = runtime._last[step["output"]].cpu()
        isolated.state = {name: runtime._last[name].cpu() for name in step["inputs"]}
        rounded_changes = {name: int((isolated.state[name].bfloat16() != reference.state[name].bfloat16()).sum())
                           for name in step["inputs"][:2]}
        isolated._steps([step])
        output = step["output"]
        results.append({"node": output, "op": step["kernel"], "changed_bf16_operands": rounded_changes,
                        "same_inputs": compare(torch, actual, isolated.state[output]),
                        "independent_graph": compare(torch, actual, reference.state[output])})
    return results


def native_models(torch, root, compare_legacy=False):
    from exp.full_ml_benchmark.repos.bench_repos import get_workload

    for name in MODELS:
        spec = get_workload(name, "large")
        model, inputs, _ = spec["make_case"](spec["seed"])
        model.eval()
        device_values = tuple(x.cuda() for x in inputs)
        checks, calls, outputs = {}, {}, {}
        with ExitStack() as resources:
            variants = [(mode, mode) for mode in ("fp32", BF16_MATH)]
            if compare_legacy:
                variants.append(("bf16_legacy", BF16_MATH))
            for variant, math_mode in variants:
                plan = optimize_plan(capture_model(model, inputs, math_mode=math_mode, dropout="eval"))
                if variant == "bf16_legacy":
                    plan.pop("bf16_kernel_policy", None)
                weights = extract_weights(model, plan)
                destination = root / name / variant
                build_bundle(plan, weights, destination, cache=False, sass_listings=False)
                runtime = resources.enter_context(Runtime.load(destination))
                output = plan["loss_output"]
                reference = CPUReference(plan, weights)
                expected = reference.forward(inputs)[output]
                actual = runtime.forward(device_values)[output]
                runtime.synchronize()
                outputs[variant] = actual.cpu()
                checks[variant] = {**compare(torch, actual, expected), "tensor_recipes": len(tensor_recipes(plan))}
                if variant == BF16_MATH:
                    checks[variant]["matrix_checks"] = matrix_checks(torch, plan, weights, runtime, reference)
                calls[variant] = lambda runtime=runtime: runtime.forward(device_values)
                for _ in range(3):
                    calls[variant]()
                runtime.synchronize()
            timings, orders = measure(torch, calls)
        row = {"case": name, "config": spec["config"], "checks": checks, "gpu_us": timings, "sample_orders": orders}
        if compare_legacy:
            row["bf16_bitwise_equal"] = torch.equal(outputs[BF16_MATH].view(torch.int32),
                                                   outputs["bf16_legacy"].view(torch.int32))
        yield row


def training_cases(torch, root, compare_legacy=False):
    from exp.full_ml_benchmark.repos.bench_repos import get_workload

    spec = get_workload("residual_regression", "large")
    model, inputs, target = spec["make_case"](spec["seed"])
    plan = optimize_plan(capture_model(model, inputs, math_mode=BF16_MATH))
    weights = extract_weights(model, plan)
    expected = CPUReference(plan, weights)
    gold = expected.train_step(inputs, target, spec["lr"])
    device_inputs, device_target = tuple(x.cuda() for x in inputs), target.cuda()
    variants = {BF16_MATH: plan}
    if compare_legacy:
        legacy = dict(plan)
        legacy.pop("bf16_kernel_policy", None)
        variants["bf16_legacy"] = legacy
    checks, snapshots, calls = {}, {}, {}
    with ExitStack() as resources:
        for variant, candidate in variants.items():
            destination = root / variant
            build_bundle(candidate, weights, destination, cache=False, sass_listings=False)
            runtime = resources.enter_context(Runtime.load(destination))
            calls[variant] = lambda runtime=runtime: runtime.train_step(device_inputs, device_target, spec["lr"])
            result = calls[variant]()
            runtime.synchronize()
            tensors = {key: (result[key], gold[key]) for key in ("loss", "prediction")}
            for name, param in runtime.weights.items():
                tensors[f"weight:{name}"] = (param, expected.weights[name])
            for group in ("inputs", "parameters"):
                for name, grad in result["gradients"][group].items():
                    tensors[f"grad:{group}:{name}"] = (grad, gold["gradients"][group][name])
            checks[variant] = {key: compare(torch, actual, wanted) for key, (actual, wanted) in tensors.items()}
            snapshots[variant] = {key: actual.cpu().view(torch.int32) for key, (actual, _) in tensors.items()}
            for _ in range(3):
                calls[variant]()
            runtime.synchronize()
        timings, orders = measure(torch, calls)
    row = {"case": spec["case"], "config": spec["config"], "checks": checks, "gpu_us": timings,
           "sample_orders": orders}
    if compare_legacy:
        row["bf16_bitwise_equal"] = {key: torch.equal(value, snapshots["bf16_legacy"][key])
                                     for key, value in snapshots[BF16_MATH].items()}
    yield row


def linear_cases(torch, root, compare_legacy=False):
    import triton
    from exp.ml_suite.engines import Blas
    from exp.triton_parity.a100_review.bf16_triton import linear

    for m, n, k in LINEAR:
        model = torch.nn.Linear(k, n, bias=False)
        x = torch.randn(m, k) * 0.125
        weight = model.weight.detach().clone()
        expected = x.bfloat16().float() @ weight.bfloat16().float().T
        a, b = x.cuda(), weight.cuda()
        packed_a, packed_b = a.bfloat16(), b.bfloat16()
        output = torch.empty((m, n), device="cuda")
        vendor_output = torch.empty_like(output)
        destination = root / f"linear_{m}_{n}_{k}"
        # Runtime.forward owns all production packing and padding work.
        plan = optimize_plan(capture_model(model, x, math_mode=BF16_MATH))
        weights = extract_weights(model, plan)
        build_bundle(plan, weights, destination, sass_listings=False)
        with ExitStack() as resources:
            runtime = resources.enter_context(Runtime.load(destination))
            cublas = Blas()
            resources.callback(cublas.close)
            runtime._initialize(a.device)
            runtime._graph_capable = False
            def oa():
                return runtime.forward((a,))[runtime.plan["loss_output"]]

            def cublas_ready():
                cublas.product(packed_a, packed_b, vendor_output, tb=True)
                return vendor_output

            def cublas_cast():
                cublas.product(a.bfloat16(), b.bfloat16(), vendor_output, tb=True)
                return vendor_output

            def triton_call(bm, bn):
                linear[(triton.cdiv(m, bm), triton.cdiv(n, bn))](a, b, output, m, n, k, bm, bn, 32, num_warps=4)
                return output

            variants = {"oa": oa, "cublas_ready": cublas_ready, "cublas_cast": cublas_cast,
                        **{f"triton_{bm}x{bn}": (lambda bm=bm, bn=bn: triton_call(bm, bn))
                           for bm, bn in ((32, 64), (64, 64), (64, 128))}}
            oa_runtimes = {"oa": runtime}
            if compare_legacy:
                legacy_plan = dict(plan)
                legacy_plan.pop("bf16_kernel_policy", None)
                legacy = destination.with_name(destination.name + "_legacy")
                build_bundle(legacy_plan, weights, legacy, sass_listings=False)
                oa_runtimes["oa_legacy"] = resources.enter_context(Runtime.load(legacy))
                legacy_runtime = oa_runtimes["oa_legacy"]
                legacy_runtime._initialize(a.device)
                legacy_runtime._graph_capable = False
                variants["oa_legacy"] = lambda: legacy_runtime.forward((a,))[legacy_runtime.plan["loss_output"]]
            graphs, checks = {}, {}
            for name, call in variants.items():
                checks[name] = compare(torch, call(), expected)
                if not checks[name]["mismatches"]:
                    graphs[name] = capture(torch, call, oa_runtimes.get(name))
            timings, orders = measure(torch, {name: graph.replay for name, (graph, _) in graphs.items()}, graph=True)
            graphs.clear()
        yield {"case": [m, n, k], "checks": checks, "gpu_us": timings, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    suites = {"linear": linear_cases, "models": native_models, "training": training_cases}
    parser.add_argument("--suite", choices=suites, required=True)
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(43)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "samples": SAMPLES, "repetitions": REPEATS, "suite": args.suite, "results": []}
    with tempfile.TemporaryDirectory(prefix="oa-bf16-") as workspace, torch.no_grad():
        bench = suites[args.suite]
        for row in bench(torch, Path(workspace), args.compare_legacy):
            report["results"].append(row)
            print(json.dumps(row), flush=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
