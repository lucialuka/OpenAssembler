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
from openassembler.modelfront.kernels_selected_linear import selected_linear_policy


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


def torch_projection(x, weight, bias, index, output):
    import torch

    return torch.gather(torch.nn.functional.linear(x, weight, bias), -1, index, out=output)


def spec(tensor, **attrs):
    return {"shape": list(tensor.shape), **attrs}


def graph_replay(driver, resources, launches, stream):
    graph, executable, _ = driver.kernel_graph(launches * REPEATS)
    resources.callback(driver.destroy_graph, graph, executable)
    return lambda: driver.launch_graph(executable, stream)


def benchmark(torch, root, cases, use_inductor):
    torch.empty(1, device="cuda")
    driver = Driver()
    stream = torch.cuda.current_stream().cuda_stream
    inductor = torch.compile(torch_projection, dynamic=False, fullgraph=True) if use_inductor else None

    for batch, width, depth, count, use_bias in cases:
        x = torch.randn(batch, depth) / 8
        weight = torch.randn(width, depth) / 8
        bias = torch.randn(width) / 16 if use_bias else None
        index = torch.randint(width, (batch, count))
        expected = torch.nn.functional.linear(x, weight, bias).gather(-1, index)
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
        gather = emit_kernel("gather", [spec(dense), index_spec], spec(actual), {"dim": 1})

        checks, runs = {}, {}
        with ExitStack() as resources:
            launches = [compile_launch(root, resources, driver, dense_kernel, (*matrix, dense), "linear"),
                        compile_launch(root, resources, driver, gather, (dense, index, actual, status), "gather")]
            runs["oa_unfused"] = graph_replay(driver, resources, launches, stream)
            variants = {f"oa_selected_{picks}": {"picks_per_block": picks} for picks in (4, 8, 16)}
            if depth <= 1024:
                variants["oa_selected_whole"] = {"picks_per_block": 4, "whole_depth": True}
            for label, attrs in variants.items():
                kernel = emit_kernel("linear_gather", [*linear_specs, index_spec], spec(actual), attrs)
                launch = compile_launch(root, resources, driver, kernel, (*matrix, index, actual, status), label)
                runs[label] = graph_replay(driver, resources, [launch], stream)
            controls = {"pytorch": torch_projection}
            if inductor is not None:
                controls["inductor"] = inductor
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
                elif label.startswith("oa_selected"):
                    checks[label]["same_bits_as_unfused"] = torch.equal(got.view(torch.int32), unfused.view(torch.int32))
            assert not status.item()
            times, orders = measure(torch, runs, graph=True)
        policy = selected_linear_policy(x.shape, weight.shape, index.shape)
        yield {"batch": batch, "width": width, "depth": depth, "count": count, "bias": use_bias, "policy": policy,
               "dense_intermediate_bytes": dense.numel() * dense.element_size(), "checks": checks,
               "gpu_us": times, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--boundary-sweep", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(11)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "samples": SAMPLES, "repeats": REPEATS, "results": []}
    with tempfile.TemporaryDirectory(prefix="oa-selected-linear-") as folder:
        for row in benchmark(torch, Path(folder), BOUNDARY_CASES if args.boundary_sweep else CASES, args.inductor):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["batch"], row["width"], row["depth"], row["count"],
                  {name: round(x["median"], 2) for name, x in row["gpu_us"].items()}, flush=True)
