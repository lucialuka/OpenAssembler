"""Verify native decode attention and compare resident A100 inference latencies."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
import math
from pathlib import Path
import tempfile

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.runtime import Runtime


# Batch, query heads, KV heads, query length, KV length, key/value features, mask policy.
CASES = (
    (1, 8, 2, 1, 33, 64, 64, "none"), (1, 8, 2, 1, 257, 64, 64, "none"),
    (1, 8, 2, 1, 2048, 64, 64, "none"), (1, 8, 2, 1, 8192, 64, 64, "none"),
    (4, 16, 4, 1, 2049, 64, 64, "none"), (1, 32, 8, 1, 4097, 128, 128, "none"),
    (2, 8, 2, 3, 257, 40, 32, "bool"), (1, 4, 2, 4, 1025, 64, 96, "additive"),
    (1, 8, 2, 1, 4097, 64, 64, "causal"),
)
EDGE_CASES = CASES + ((1, 2, 1, 2, 3, 8, 3, "additive"), (1, 5, 1, 4, 65, 24, 39, "bool"),
                      (1, 6, 2, 4, 2, 64, 32, "causal"), (1, 8, 2, 1, 32767, 64, 64, "bool"),
                      (1, 4, 4, 1, 131, 64, 17, "none"), (2, 4, 4, 1, 1, 32, 7, "none"),
                      (2, 4, 4, 2, 73, 48, 64, "bool"))
CACHE_CASES = ((1, 8, 2, 1, 257, 64, 64, "bool"), (1, 8, 2, 1, 2048, 64, 64, "none"),
               (1, 8, 2, 1, 8192, 64, 64, "none"), (4, 16, 4, 1, 2049, 64, 64, "none"))
TOLERANCE = {"rtol": 1e-4, "atol": 8e-6}


def make_case(torch, workload, *, cache_step=False):
    b, h, g, q, k, d, dv, policy = workload
    causal, grouped = policy == "causal", h != g
    scale = -0.25 if policy == "additive" else d ** -0.5

    class Model(torch.nn.Module):
        def forward(self, query, key, value, mask=None):
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, is_causal=causal, enable_gqa=grouped, scale=scale)

    class CachedModel(Model):
        def forward(self, query, past_key, past_value, new_key, new_value, mask=None):
            key = torch.cat((past_key, new_key), dim=-2)
            value = torch.cat((past_value, new_value), dim=-2)
            return super().forward(query, key, value, mask), key, value

    x = (torch.randn(b, h, q, d) * 0.375, torch.randn(b, g, k, d) * 0.375, torch.randn(b, g, k, dv) * 0.375)
    if policy == "bool":
        mask = torch.rand(b, 1, q, k) > 0.3
        mask[0, 0, 0] = False
        mask[..., :64] = False
        if b > 1:
            mask[-1, ..., -1] = True
        x += (mask,)
    elif policy == "additive":
        mask = torch.randn(h, q, k)
        mask[0, 0, :] = float("-inf")
        mask[..., ::3] = float("-inf")
        x += (mask,)
    if cache_step:
        query, key, value, *mask = x
        x = (query, key[..., :-1, :].contiguous(), value[..., :-1, :].contiguous(),
             key[..., -1:, :].contiguous(), value[..., -1:, :].contiguous(), *mask)
    return (CachedModel() if cache_step else Model()).eval(), x, causal, scale


def _shifted_cuda(torch, source, check_only):
    if not check_only:
        return source.cuda()
    allocation = torch.empty(source.numel() + 2, dtype=source.dtype, device="cuda")
    view = allocation[1:-1].view(source.shape)
    view.copy_(source)
    return view


def _check(torch, actual, expected):
    if isinstance(expected, tuple):
        actual, *cache = actual
        expected, *expected_cache = expected
        for got, want in zip(cache, expected_cache, strict=True):
            torch.testing.assert_close(got.cpu(), want, rtol=0.0, atol=0.0)
    else:
        cache = []
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, **TOLERANCE)
    return {"elements": expected.numel(), "max_abs": (actual - expected).abs().max().item(),
            "exact_cache_elements": sum(x.numel() for x in cache)}


def forward_temporary_bytes(plan):
    """Sum logical forward temporaries once per allocation root."""
    aliases = plan.get("aliases", {})
    outputs = set()
    for name in plan["outputs"]:
        while name in aliases:
            name = aliases[name]["source"]
        outputs.add(name)
    dtype_bytes = {"f32": 4, "i64": 8, "bool": 1}
    specs = plan["buffers"]
    return sum(math.prod(specs[name]["shape"]) * dtype_bytes[specs[name]["dtype"]]
               for name in {step["output"] for step in plan["steps"]} - aliases.keys() - outputs)


def benchmark(torch, root, *, inductor=False, triton=False, check_only=False, cache_step=False):
    if triton:
        from exp.triton_parity.a100_review.decode_attention_triton import attention, workspace
    cases = CACHE_CASES if cache_step else EDGE_CASES if check_only else CASES
    for index, workload in enumerate(cases):
        model, host, causal, scale = make_case(torch, workload, cache_step=cache_step)
        captured = capture_model(model, host)
        plan = optimize_plan(captured, inference=True, reuse_storage=True)
        if not plan.get("inference_only"):
            raise RuntimeError(f"decode workload unexpectedly used materialized attention: {workload}")
        weights = extract_weights(model, plan)
        tensor_input = tuple(_shifted_cuda(torch, x, check_only) for x in host)
        expected = model(*host)
        candidates = {"fused": plan} if check_only else {
            "fused": plan, "materialized": optimize_plan(captured, reuse_storage=True)}
        graphs, checks, launches = {}, {}, {}
        with ExitStack() as resources:
            for name, candidate in candidates.items():
                destination = root / str(index) / name
                build_bundle(candidate, weights, destination, cache=False, sass_listings=False)
                runtime = resources.enter_context(Runtime.load(destination))
                outputs = candidate["outputs"]

                def native(engine=runtime, output_names=outputs):
                    result = engine.forward(tensor_input)
                    return tuple(result[name] for name in output_names) if cache_step else result[output_names[0]]

                result = native()
                runtime.synchronize()
                checks[name] = _check(torch, result, expected)
                launches[name] = len(runtime.launch_ledger)
                if check_only:
                    runtime.poison_workspace()
                    result = native()
                    runtime.synchronize()
                    _check(torch, result, expected)
                else:
                    runtime._graph_capable = False
                    graphs[name], _ = capture(torch, native, runtime)
            if not check_only:
                calls = {"pytorch": partial(model, *tensor_input)}
                if inductor:
                    calls["inductor"] = partial(torch.compile(model, dynamic=False, fullgraph=True), *tensor_input)
                if triton:
                    if cache_step:
                        query, past_key, past_value, new_key, new_value, *mask = tensor_input
                        key = query.new_empty(expected[1].shape)
                        value = query.new_empty(expected[2].shape)
                        out_shape = expected[0].shape
                    else:
                        query, key, value, *mask = tensor_input
                        out_shape = expected.shape
                    for tile in (32, 64, 128):
                        work = workspace(query, key, value, causal, tile)
                        out = query.new_empty(out_shape)
                        triton_call = partial(attention, query, key, value, mask[0] if mask else None,
                                              out, work, causal=causal, scale=scale, tile=tile)
                        if cache_step:
                            def step(call=triton_call):
                                torch.cat((past_key, new_key), dim=-2, out=key)
                                torch.cat((past_value, new_value), dim=-2, out=value)
                                return call(), key, value

                            calls[f"triton_{tile}"] = step
                        else:
                            calls[f"triton_{tile}"] = triton_call
                for name, call in calls.items():
                    try:
                        graphs[name], outputs = capture(torch, call)
                        graphs[name].replay()
                        torch.cuda.synchronize()
                        checks[name] = _check(torch, outputs[-1], expected)
                    except (AssertionError, RuntimeError) as error:
                        checks[name] = {"error": str(error)}
                        graphs.pop(name, None)
                times, orders = measure(torch, {name: graph.replay for name, graph in graphs.items()}, graph=True)
            else:
                times, orders = {}, []
        if inductor:
            torch.compiler.reset()
        yield {"case": workload, "checks": checks, "launches": launches,
               "logical_forward_temporary_bytes": {name: forward_temporary_bytes(p) for name, p in candidates.items()},
               "step_kernels": [s["kernel"] for s in plan["steps"]], "gpu_us": times, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--triton", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--cache-step", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(73)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "samples": SAMPLES,
              "repeats": REPEATS, "check_only": args.check_only, "cache_step": args.cache_step, "results": []}
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="oa-decode-attention-") as directory:
        for row in benchmark(torch, Path(directory), inductor=args.inductor, triton=args.triton,
                             check_only=args.check_only, cache_step=args.cache_step):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["case"], {name: round(x["median"], 3) for name, x in row["gpu_us"].items()}, flush=True)
