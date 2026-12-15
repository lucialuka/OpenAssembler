"""Compare optional TF32x3 projections with IEEE FP32 model inference on A100."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from exp.full_ml_benchmark.repos.bench_repos import get_workload
from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle, prepare, tensor_recipes
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.precision import TF32X3_MATH
from openassembler.modelfront.runtime import Runtime


MODELS = ("residual_regression", "causal_decoder", "llama_mini_lm", "vit_encoder")
# M, N, K, bias. Run the same wide output with and without bias to expose
# the cost of handling the epilogue separately.
LINEAR = ((512, 4096, 1024, True), (1024, 1408, 512, True), (1024, 512, 1408, True),
          (2048, 8192, 512, True), (2048, 8192, 512, False), (513, 1025, 513, True), (512, 1024, 4096, True))


def cases(torch, operators):
    if operators:
        for m, n, k, bias in LINEAR:
            model = torch.nn.Linear(k, n, bias=bias)
            with torch.no_grad():
                model.weight.copy_(torch.randn_like(model.weight) / 8)
            suffix = "" if bias else "-no-bias"
            yield f"{m}x{n}x{k}{suffix}", model, (torch.randn(m, k) / 8,), 1e-4, 1e-5
        return
    for name in MODELS:
        spec = get_workload(name, "large")
        model, inputs, _ = spec["make_case"](spec["seed"])
        yield name, model, inputs, spec["rtol"], spec["atol"]


def check(torch, value, expected, rtol, atol):
    return {"elements": expected.numel(), "mismatches": int((~torch.isclose(value, expected, rtol=rtol, atol=atol)).sum()),
            "max_absolute_error": float((value - expected).abs().max())}


def benchmark(torch, root, operators, ind, triton):
    for name, model, host, rtol, atol in cases(torch, operators):
        model.eval()
        plans = {label: optimize_plan(capture_model(model, host, dropout="eval", math_mode=mode))
                 for label, mode in (("openassembler_fp32", "fp32"), ("openassembler_tf32x3", TF32X3_MATH))}
        weights = extract_weights(model, plans["openassembler_fp32"])
        inputs = tuple(x.cuda() for x in host)
        gpu_model = model.cuda()
        device_weights = {key: value.cuda() for key, value in weights.items()}
        if operators:
            device_weights = {spec["name"]: getattr(gpu_model, spec["target"])
                              for spec in plans["openassembler_fp32"]["parameters"]}
        expected = gpu_model(*inputs)
        shared_output = torch.empty_like(expected) if operators else None
        recipes = list(tensor_recipes(plans["openassembler_tf32x3"]).values())
        if not recipes:
            # Confirm the precision setting has no effect on these kernels.
            assert prepare(plans["openassembler_fp32"]) == prepare(plans["openassembler_tf32x3"])
        checks, graphs = {}, {}
        with ExitStack() as resources:
            for label, plan in plans.items():
                destination = root / name / label
                build_bundle(plan, weights, destination, cache=False, sass_listings=False)
                native = resources.enter_context(Runtime.load(destination))
                output = plan["outputs"][0]

                def forward(native=native, output=output):
                    return native.forward(inputs, parameters=device_weights)[output]

                forward()
                native.synchronize()
                # The first forward initializes CUDA support. Capture all
                # candidates with Torch after disabling Runtime's own graphs.
                native._graph_capable = False
                if shared_output is not None:
                    native.buffers[output] = shared_output
                result = forward()
                native.synchronize()
                checks[label] = check(torch, result, expected, rtol, atol)
                if not checks[label]["mismatches"] and (recipes or label == "openassembler_fp32"):
                    graphs[label], _ = capture(torch, forward, native)
            graphs["pytorch"], _ = capture(torch, lambda: gpu_model(*inputs))
            if ind:
                compiled = torch.compile(gpu_model, fullgraph=True, dynamic=False)
                graph, obtained = capture(torch, lambda: compiled(*inputs))
                graph.replay()
                torch.cuda.synchronize()
                checks["inductor"] = check(torch, obtained[-1], expected, rtol, atol)
                if not checks["inductor"]["mismatches"]:
                    graphs["inductor"] = graph
            if triton:
                from exp.triton_parity.a100_review.tf32_triton import projection

                for tile_rows in (32, 64):
                    label = f"triton_tf32x3_{tile_rows}x64"

                    def project(tile_rows=tile_rows):
                        return projection(inputs[0], gpu_model.weight, gpu_model.bias, shared_output, tile_rows)

                    checks[label] = check(torch, project(), expected, rtol, atol)
                    if not checks[label]["mismatches"]:
                        graphs[label], _ = capture(torch, project)
            times, sequence = measure(torch, {label: graph.replay for label, graph in graphs.items()}, graph=True)
        if ind:
            torch.compiler.reset()
        yield {"case": name, "rtol": rtol, "atol": atol, "checks": checks, "gpu_us": times, "sample_orders": sequence,
               "tf32x3_projections": [item.signature for item in recipes]}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators", action="store_true")
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--triton", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.triton and not args.operators:
        parser.error("--triton requires --operators")
    torch.manual_seed(43)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "samples": SAMPLES, "repeats": REPEATS,
              "results": []}
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="oa-tf32-projection-") as directory:
        for row in benchmark(torch, Path(directory), args.operators, args.inductor, args.triton):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["case"], row["checks"], {key: round(value["median"], 2) for key, value in row["gpu_us"].items()},
                  flush=True)
    if any(check["mismatches"] for row in report["results"] for check in row["checks"].values()):
        raise SystemExit(1)
