"""Compare compact FP32 attention products and full-model inference on A100."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.runtime import Runtime


# Batch size, query heads, KV heads, query length, KV length, head width, causal.
CASES = (
    (8, 8, 4, 128, 128, 64, True), (8, 8, 8, 256, 256, 64, True),
    (2, 8, 2, 512, 512, 64, True), (3, 4, 2, 65, 97, 40, True),
    (4, 8, 2, 64, 64, 32, True), (16, 6, 6, 197, 197, 64, False),
)
MODELS = ("llama_mini_lm", "causal_decoder", "vit_encoder")


def attention_cases(torch):
    class Attention(torch.nn.Module):
        def __init__(self, causal, grouped):
            super().__init__()
            self.causal, self.grouped = causal, grouped

        def forward(self, query, key, value):
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=self.causal, enable_gqa=self.grouped)

    for b, h, g, q, k, d, causal in CASES:
        label = f"attention-{b}-{h}-{g}-{q}-{k}-{d}"
        inputs = tuple(torch.randn(b, heads, rows, d) / 4 for heads, rows in ((h, q), (g, k), (g, k)))
        yield label, Attention(causal, h != g), inputs, 1e-4, 1e-5


def model_cases():
    from exp.full_ml_benchmark.repos.bench_repos import get_workload

    for label in MODELS:
        spec = get_workload(label, "large")
        model, inputs, _ = spec["make_case"](spec["seed"])
        yield label, model, inputs, spec["rtol"], spec["atol"]


def benchmark(torch, root, *, models, inductor, triton, tune):
    for label, model, host, rtol, atol in model_cases() if models else attention_cases(torch):
        model.eval()
        captured = capture_model(model, host, dropout="eval")
        plan = optimize_plan(captured)
        with patch("openassembler.modelfront.optimization_attention.compact_attention_products"):
            legacy = optimize_plan(captured)
        variants = {"previous": legacy, "compact": plan}
        if tune:
            for tile in ("32x32", "32x64", "64x32", "64x64"):
                candidate = deepcopy(plan)
                for step in candidate["steps"]:
                    if step["kernel"] == "attention_scores":
                        step["attrs"]["tile"] = tile
                variants[f"score_{tile}"] = candidate
        weights = extract_weights(model, plan)
        tensors = tuple(x.cuda() for x in host)
        gpu_model = model.cuda()
        expected = gpu_model(*tensors)
        graphs, checks = {}, {}
        with ExitStack() as resources:
            previous = None
            for name, candidate in variants.items():
                destination = root / label / name
                build_bundle(candidate, weights, destination, cache=False, sass_listings=False)
                runtime = resources.enter_context(Runtime.load(destination))
                output_name = candidate["outputs"][0]

                def call(runtime=runtime, output_name=output_name):
                    return runtime.forward(tensors)[output_name]

                output = call()
                runtime.synchronize()
                torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)
                if previous is None:
                    previous = output.clone()
                checks[name] = {
                    "max_abs_vs_torch": (output - expected).abs().max().item(),
                    "same_bits_as_previous": torch.equal(output.view(torch.int32), previous.view(torch.int32)),
                }
                runtime._graph_capable = False  # Capture the same replay boundary for every engine.
                graphs[name], _ = capture(torch, call, runtime)
            if inductor:
                compiled = torch.compile(gpu_model, dynamic=False, fullgraph=True)
                graphs["inductor"], outputs = capture(torch, lambda: compiled(*tensors))
                graphs["inductor"].replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(outputs[-1], expected, rtol=rtol, atol=atol)
                checks["inductor"] = {"max_abs_vs_torch": (outputs[-1] - expected).abs().max().item()}
            graphs["pytorch"], _ = capture(torch, lambda: gpu_model(*tensors))
            if triton:
                from exp.triton_parity.a100_review.attention_triton import attention

                for tile in ((16, 32), (32, 32), (32, 64)):
                    name = f"triton_ieee_{tile[0]}x{tile[1]}"
                    result = torch.empty(expected.shape, device=expected.device, dtype=expected.dtype)

                    def launch(tile=tile, result=result):
                        return attention(*tensors, result, causal=model.causal, tile=tile)

                    torch.testing.assert_close(launch(), expected, rtol=rtol, atol=atol)
                    checks[name] = {"max_abs_vs_torch": (result - expected).abs().max().item()}
                    graphs[name], _ = capture(torch, launch)
            times, orders = measure(torch, {name: graph.replay for name, graph in graphs.items()}, graph=True)
        if inductor:
            torch.compiler.reset()
        yield {"case": label, "inputs": [list(x.shape) for x in host], "checks": checks,
               "attention_products": [step["attrs"] for step in plan["steps"] if step["kernel"].startswith("attention_")],
               "forward_launches": {name: sum(step["kernel"] != "copy" or step["output"] not in p.get("aliases", {})
                                               for step in p["steps"]) for name, p in variants.items()},
               "gpu_us": times, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--triton", action="store_true", help="Compare fixed IEEE FP32 Triton attention tiles")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.triton and args.models:
        parser.error("--triton is available for the standalone attention cases")
    torch.manual_seed(33)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "samples": SAMPLES,
              "repeats": REPEATS, "results": []}
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="oa-attention-") as directory:
        for row in benchmark(torch, Path(directory), models=args.models, inductor=args.inductor,
                             triton=args.triton, tune=args.tune):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["case"], row["attention_products"],
                  {name: round(value["median"], 2) for name, value in row["gpu_us"].items()}, flush=True)
