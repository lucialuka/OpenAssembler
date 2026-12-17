"""Check compact einsum projection and time resident FP32 A100 execution."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import tempfile

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from exp.triton_parity.a100_review.bench_decode_attention import forward_temporary_bytes
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.runtime import Runtime


# Batch, views, points, output channels and reduced channels.
CASES = (
    (2, 5, 19, 3, 3), (2, 6, 704, 3, 3), (2, 6, 16385, 3, 3),
    (1, 8, 4097, 4, 8), (2, 4, 1025, 8, 8),
)
EDGES = CASES + ((1, 2, 1, 1, 3), (2, 1, 129, 2, 5), (1, 8, 63, 8, 2), (2, 3, 7, 7, 5))


def _models(torch, case):
    batch, views, points, n, k = case

    class Projection(torch.nn.Module):
        def forward(self, point, weight):
            return torch.einsum("bnkj,bnij->bnki", point, weight)

    class Materialized(torch.nn.Module):
        def forward(self, point, weight):
            matrix = weight.reshape(batch * views, n, k).transpose(1, 2)
            return torch.bmm(point.reshape(batch * views, points, k), matrix).reshape(batch, views, points, n)

    cpu = (torch.randn(batch, views, points, k) * 0.375, torch.randn(batch, views, n, k) * 0.375)
    return Projection().eval(), Materialized().eval(), cpu


def _check(torch, actual, expected):
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-6)
    return {"elements": expected.numel(), "max_abs": (actual - expected).abs().max().item()}


def benchmark(torch, root, *, check_only=False, inductor=False, triton=False):
    for index, case in enumerate(EDGES if check_only else CASES):
        model, previous, host = _models(torch, case)
        expected = model(*host)
        if check_only:
            inputs = tuple(torch.empty(x.numel() + 1, device="cuda")[1:].view(x.shape).copy_(x) for x in host)
        else:
            inputs = tuple(x.cuda() for x in host)
        models = {"fused": model, "materialized": previous}
        plans, checks, graphs, launches = {}, {}, {}, {}
        with ExitStack() as stack:
            for name, candidate in models.items():
                if check_only and name == "materialized":
                    continue
                plan = optimize_plan(capture_model(candidate, host), inference=True, reuse_storage=True)
                plans[name] = plan
                if name == "fused" and [step["kernel"] for step in plan["steps"] if not step.get("view")] != ["bmm_tiny"]:
                    raise RuntimeError(f"workload unexpectedly needed packing: {case}")
                path = root / str(index) / name
                build_bundle(plan, extract_weights(candidate, plan), path, cache=False, sass_listings=False)
                runtime = stack.enter_context(Runtime.load(path))

                def native(engine=runtime, output_name=plan["outputs"][0]):
                    return engine.forward(inputs)[output_name]

                actual = native()
                runtime.synchronize()
                checks[name] = _check(torch, actual, expected)
                launches[name] = len(runtime.launch_ledger)
                if check_only:
                    runtime.poison_workspace()
                    actual = native()
                    runtime.synchronize()
                    _check(torch, actual, expected)
                else:
                    runtime._graph_capable = False
                    graphs[name], _ = capture(torch, native, runtime)
            times, orders = {}, []
            if not check_only:
                calls = {"pytorch": partial(model, *inputs)}
                if inductor:
                    calls["inductor"] = partial(torch.compile(model, dynamic=False, fullgraph=True), *inputs)
                if triton:
                    from exp.triton_parity.a100_review.einsum_tiny_triton import project

                    for block in (64, 128, 256):
                        output = torch.empty(expected.shape, device="cuda")
                        calls[f"triton_{block}"] = partial(project, *inputs, output, block)
                for name, call in calls.items():
                    graphs[name], outputs = capture(torch, call)
                    graphs[name].replay()
                    torch.cuda.synchronize()
                    checks[name] = _check(torch, outputs[-1], expected)
                times, orders = measure(torch, {name: graph.replay for name, graph in graphs.items()}, graph=True)
        if inductor:
            torch.compiler.reset()
        yield {"case": case, "checks": checks, "launches": launches, "gpu_us": times, "sample_orders": orders,
               "logical_forward_temporary_bytes": {name: forward_temporary_bytes(plan) for name, plan in plans.items()}}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--triton", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(47)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "samples": SAMPLES,
            "repeats": REPEATS, "check_only": args.check_only, "results": []}
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="oa-einsum-") as directory:
        for row in benchmark(torch, Path(directory), check_only=args.check_only,
                             inductor=args.inductor, triton=args.triton):
            data["results"].append(row)
            args.out.write_text(json.dumps(data, indent=2) + "\n")
            print(row["case"], {name: round(times["median"], 3) for name, times in row["gpu_us"].items()}, flush=True)


if __name__ == "__main__":
    main()
