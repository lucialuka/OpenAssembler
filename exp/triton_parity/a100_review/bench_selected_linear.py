"""Compare selective FP32 projection against complete projection plus gather."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from exp.triton_parity.a100_review.bench_conv_gradients import compile_launch
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_general import dense_linear_tile
from openassembler.modelfront.kernels_selected_linear import (
    pack_shared_projection, packed_projection_attrs, selected_linear_policy,
)


# Batch, output width, input width, number of picks, and bias.
CASES = (
    (512, 8192, 512, 16, True),
    (512, 4096, 1024, 32, True),
    (256, 16384, 256, 8, False),
    (32, 32768, 1024, 4, True),
    (1024, 512, 128, 32, False),
    (128, 2048, 256, 63, True),
    (128, 8192, 512, 13, False),
)
BOUNDARY_CASES = (
    (1, 32768, 1024, 4, True),
    (1, 4096, 256, 16, False),
    (8, 1024, 128, 64, True),
    (128, 1024, 128, 64, False),
    (512, 512, 128, 32, True),
    (512, 1024, 512, 16, False),
    (512, 1024, 4096, 64, True),
)
VECTOR_CASES = (
    (1, 32768, 1024, 4, True),
    (1, 4096, 256, 16, False),
    (32, 8192, 128, 4, True),
    (128, 8193, 256, 13, True),
    (256, 16384, 256, 8, False),
    (512, 8192, 512, 16, True),
    (512, 4096, 1024, 32, True),
    (128, 4096, 770, 128, True),
    (512, 4096, 512, 512, False),
    (512, 1024, 4096, 64, True),
    (384, 4096, 512, 512, True),
    (512, 4096, 256, 384, True),
)


def torch_projection(x, weight, bias, index, output):
    import torch

    return torch.gather(torch.nn.functional.linear(x, weight, bias), -1, index, out=output)


def torch_shared_projection(x, weight, bias, index, output):
    import torch

    return torch.index_select(torch.nn.functional.linear(x, weight, bias), -1, index, out=output)


def torch_packed_projection(x, weight, bias, index, output):
    import torch

    return output.copy_(torch.nn.functional.linear(x, weight.index_select(0, index),
                                                   bias.index_select(0, index) if bias is not None else None))


def spec(tensor, **attrs):
    return {"shape": list(tensor.shape), **attrs}


def graph_replay(driver, resources, launches, stream):
    graph, executable, _ = driver.kernel_graph(launches * REPEATS)
    resources.callback(driver.destroy_graph, graph, executable)
    return lambda: driver.launch_graph(executable, stream)


def benchmark(torch, root, cases, use_inductor, *, shared=False, use_triton=False):
    torch.empty(1, device="cuda")
    driver = Driver()
    stream = torch.cuda.current_stream().cuda_stream
    reference = torch_shared_projection if shared else torch_projection
    controls = {"pytorch": reference}
    if use_inductor:
        torch._dynamo.config.cache_size_limit = max(len(cases), torch._dynamo.config.cache_size_limit)
        controls["inductor"] = torch.compile(reference, dynamic=False, fullgraph=True)
        if shared:
            controls["inductor_packed"] = torch.compile(torch_packed_projection, dynamic=False, fullgraph=True)
    if use_triton:
        from functools import partial
        from exp.triton_parity.a100_review.shared_shortlist_triton import project

        for tile_rows in (16, 32):
            controls[f"triton_{tile_rows}"] = partial(project, tile_rows=tile_rows)

    for batch, width, depth, count, use_bias in cases:
        x = torch.randn(batch, depth) / 8
        weight = torch.randn(width, depth) / 8
        bias = torch.randn(width) / 16 if use_bias else None
        index = torch.randint(width, (count,) if shared else (batch, count))
        if shared:
            index[1] = index[0]
        expected = reference(x, weight, bias, index, torch.empty(batch, count))
        x, weight, index = x.cuda(), weight.cuda(), index.cuda()
        bias = bias.cuda() if bias is not None else None
        actual = torch.empty_like(expected, device="cuda")
        dense = torch.empty(batch, width, device="cuda")
        status = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        matrix = (x, weight, bias) if use_bias else (x, weight)
        linear_specs = [spec(tensor) for tensor in matrix]
        index_spec = spec(index, dtype="i64")
        tile = dense_linear_tile(batch, width, depth)
        options = {"forward_tile": tile, "vector_loads": depth % 16 == 0} if tile else {}
        dense_kernel = emit_kernel("linear", linear_specs, spec(dense), options)
        gather = emit_kernel("index_select" if shared else "gather", [spec(dense), index_spec], spec(actual), {"dim": 1})

        checks, runs = {}, {}
        with ExitStack() as resources:
            launches = [compile_launch(root, resources, driver, dense_kernel, (*matrix, dense), "linear"),
                        compile_launch(root, resources, driver, gather, (dense, index, actual, status), "gather")]
            runs["oa_unfused"] = graph_replay(driver, resources, launches, stream)
            if shared:
                launches = []
                compact = [x]
                for tensor in matrix[1:]:
                    selected = torch.empty((count, *tensor.shape[1:]), device="cuda")
                    kernel = emit_kernel("index_select", [spec(tensor), index_spec], spec(selected), {"dim": 0})
                    launches.append(compile_launch(root, resources, driver, kernel, (tensor, index, selected, status), "pack"))
                    compact.append(selected)
                packed_specs = [spec(tensor) for tensor in compact]
                packed_attrs = packed_projection_attrs(batch, depth, count)
                variants = {"oa_packed": {}}
                if packed_attrs:
                    variants["oa_packed_tiled"] = packed_attrs
                for label, attrs in variants.items():
                    kernel = emit_kernel("linear", packed_specs, spec(actual), attrs)
                    product = compile_launch(root, resources, driver, kernel, (*compact, actual), label)
                    runs[label] = graph_replay(driver, resources, [*launches, product], stream)
            variants = ({f"oa_selected_{picks}": {"picks_per_block": picks} for picks in (4, 8, 16)}
                        if depth % 32 == 0 and (not shared or count <= 128) else {})
            if variants and depth <= 1024 and (not shared or count <= 64):
                variants["oa_selected_whole"] = {"picks_per_block": 4, "whole_depth": True}
            for label, attrs in variants.items():
                kernel = emit_kernel("linear_gather", [*linear_specs, index_spec], spec(actual), attrs)
                launch = compile_launch(root, resources, driver, kernel, (*matrix, index, actual, status), label)
                runs[label] = graph_replay(driver, resources, [launch], stream)
            for label, fn in controls.items():
                graph, _ = capture(torch, lambda fn=fn: fn(x, weight, bias, index, actual))
                runs[label] = graph.replay

            unfused = None
            for label, run in runs.items():
                actual.fill_(float("nan"))
                run()
                torch.cuda.synchronize()
                got = actual.cpu()
                torch.testing.assert_close(got, expected, rtol=3e-4, atol=4e-5)
                checks[label] = {"max_abs_vs_cpu": (got - expected).abs().max().item()}
                if label == "oa_unfused":
                    unfused = got
                elif label.startswith(("oa_selected", "oa_packed")):
                    checks[label]["same_bits_as_unfused"] = torch.equal(got.view(torch.int32), unfused.view(torch.int32))
                    if shared:
                        assert checks[label]["same_bits_as_unfused"], (label, batch, width, depth, count)
            assert not status.item()
            times, orders = measure(torch, runs, graph=True)
        policy = selected_linear_policy(x.shape, weight.shape, (batch, count) if shared else index.shape, shared=shared)
        if shared and pack_shared_projection(x.shape, weight.shape, count, policy):
            policy = {"pack_weights": True, **packed_projection_attrs(batch, depth, count)}
        yield {"batch": batch, "width": width, "depth": depth, "count": count, "bias": use_bias, "policy": policy,
               "dense_intermediate_bytes": dense.numel() * dense.element_size(), "checks": checks,
               "gpu_us": times, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--triton", action="store_true")
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--boundary-sweep", action="store_true")
    suites.add_argument("--shared-index", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.triton and not args.shared_index:
        parser.error("--triton requires --shared-index")
    torch.manual_seed(11)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "samples": SAMPLES, "repeats": REPEATS, "results": []}
    with tempfile.TemporaryDirectory(prefix="oa-selected-linear-") as folder:
        cases = VECTOR_CASES if args.shared_index else BOUNDARY_CASES if args.boundary_sweep else CASES
        for row in benchmark(torch, Path(folder), cases, args.inductor, shared=args.shared_index, use_triton=args.triton):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["batch"], row["width"], row["depth"], row["count"],
                  {name: round(x["median"], 2) for name, x in row["gpu_us"].items()}, flush=True)
