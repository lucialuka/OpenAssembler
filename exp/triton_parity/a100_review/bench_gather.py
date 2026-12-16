"""Pair FP32 gather and index_select against PyTorch and Inductor."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from exp.triton_parity.a100_review.bench_conv_gradients import compile_launch
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_indexing import COLUMN_TILES, index_select_mask_shape


CASES = (
    ((512, 2048), (512, 16), 1),
    ((512, 4096), (512, 128), 1),
    ((512, 1024), (512, 512), 1),
    ((32, 257), (32, 37), 1),
    ((1, 4096), (1, 128), 1),
    ((64, 197, 64), (64, 37, 64), 1),
    ((16, 67, 71), (13, 19, 35), 1),
)
BOUNDARY_CASES = (
    ((32, 512), (32, 16), 1),
    ((64, 1024), (64, 8), 1),
    ((128, 1024), (128, 16), 1),
    ((128, 4096), (128, 2), 1),
    ((256, 2048), (256, 4), 1),
    ((256, 2048), (256, 8), 1),
    ((256, 3072), (256, 16), 1),
    ((512, 2048), (512, 32), 1),
    ((1024, 4096), (1024, 16), 1),
)
COLUMN_CASES = (
    ((64, 197, 64), (64, 37, 64), 1),
    ((64, 197, 64), (64, 131, 64), 1),
    ((33, 131, 67), (33, 17, 67), 1),
    ((171, 1536), (29, 1536), 0),
    ((16, 31, 33, 7), (16, 8, 33, 7), 1),
    ((13, 33, 35), (13, 17, 35), 1),
    ((1, 13, 3), (1, 41, 3), 1),
)
INDEX_SELECT_CASES = (
    ((512, 2048), 16, 1),
    ((512, 4096), 128, 1),
    ((64, 197, 64), 131, 1),
    ((171, 1536), 29, 0),
    ((512, 768), 384, 0),
    ((3, 257, 127), 73, 1),
)


def torch_gather(src, index, output, dim):
    import torch

    return torch.gather(src, dim, index, out=output)


def scatter(seed, index, output, dim):
    return output.zero_().scatter_add_(dim, index, seed)


def torch_select(src, index, output, dim):
    import torch

    return torch.index_select(src, dim, index, out=output)


def select_backward(seed, index, output, dim):
    return output.zero_().index_add_(dim, index, seed)


def benchmark(torch, root, cases, use_inductor, *, compact=False):
    torch.empty(1, device="cuda")
    driver = Driver()
    stream = torch.cuda.current_stream().cuda_stream
    compiled = {}
    torch_forward, torch_backward = (torch_select, select_backward) if compact else (torch_gather, scatter)
    if use_inductor:
        torch._dynamo.config.cache_size_limit = max(len(cases), torch._dynamo.config.cache_size_limit)
        compiled = {fn: torch.compile(fn, dynamic=False, fullgraph=True) for fn in (torch_forward, torch_backward)}
    for storage, selected, axis in cases:
        index_shape = (selected,) if compact else selected
        if compact:
            selected = (*storage[:axis], *index_shape, *storage[axis + 1:])
        src = torch.randint(-20, 21, storage).float() / 16
        index = torch.randint(storage[axis], index_shape, dtype=torch.int64)
        seed = torch.randint(-20, 21, selected).float() / 16
        src_dev, index_dev, seed_dev = src.cuda(), index.cuda(), seed.cuda()
        status = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        index_spec = {"shape": list(index_shape), "dtype": "i64"}
        forward = "index_select" if compact else "gather"
        routes = (
            (forward, src_dev, torch_forward(src, index, torch.empty(selected), axis), torch_forward),
            (forward + "_backward", seed_dev, torch_backward(seed, index, torch.empty_like(src), axis), torch_backward),
        )
        for op, operand, expected, eager in routes:
            actual = torch.empty_like(expected, device="cuda")
            extra = (status,) if op == forward else ()
            candidates = {"oa": {}}
            if op == "index_select_backward":
                candidates["oa_index_mask"] = {}
            if op == "gather_backward" and axis == len(storage) - 1 and storage[:-1] == selected[:-1]:
                candidates["oa_shared_fiber"] = {"shared_fiber": True}
            if op == "gather_backward" and axis != len(storage) - 1 and cases == COLUMN_CASES:
                for tile in COLUMN_TILES:
                    if tile * (storage[axis] + 2 * selected[axis]) <= 8192:
                        candidates[f"oa_shared_columns_{tile}"] = {"shared_columns": tile}
                        if tile == 8:
                            candidates["oa_columns_unroll_8"] = {"shared_columns": 8, "column_unroll": 4}
            with ExitStack() as resources:
                runs, checks = {}, {}
                for label, opts in candidates.items():
                    specs, args, launches = [{"shape": list(operand.shape)}, index_spec], (operand, index_dev), []
                    if label == "oa_index_mask":
                        shape = index_select_mask_shape(storage, index_shape, axis)
                        mask = torch.empty(shape, dtype=torch.int64, device="cuda")
                        mask_spec = {"shape": list(shape), "dtype": "i64"}
                        build_mask = emit_kernel("index_select_mask", [index_spec], mask_spec, {"wrap_negative": False})
                        launches.append(compile_launch(root, resources, driver, build_mask, (index_dev, mask), label))
                        specs.append(mask_spec)
                        args = (*args, mask)
                    kernel = emit_kernel(op, specs,
                                         {"shape": list(expected.shape)}, {"dim": axis, **opts})
                    launches.append(compile_launch(root, resources, driver, kernel, (*args, actual, *extra), label))
                    graph, executable, _ = driver.kernel_graph(launches * REPEATS)
                    resources.callback(driver.destroy_graph, graph, executable)
                    runs[label] = lambda executable=executable: driver.launch_graph(executable, stream)
                torch_calls = {"pytorch": eager}
                if use_inductor:
                    torch_calls["inductor"] = compiled[eager]
                for label, fn in torch_calls.items():
                    graph, outputs = capture(torch, lambda fn=fn: fn(operand, index_dev, actual, axis))
                    runs[label] = graph.replay
                for label, run in runs.items():
                    actual.fill_(float("nan"))
                    run()
                    torch.cuda.synchronize()
                    checks[label] = torch.equal(actual.cpu(), expected)
                    if not checks[label]:
                        raise RuntimeError(f"{op} {label} failed on {storage} / {selected}")
                assert not status.item()
                times, orders = measure(torch, runs, graph=True)
            yield {"op": op, "input": list(storage), "index": list(index_shape), "dim": axis,
                   "exact": checks, "gpu_us": times, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inductor", action="store_true")
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--boundary-sweep", action="store_true")
    suites.add_argument("--column-sweep", action="store_true")
    suites.add_argument("--index-select", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(43)
    torch.set_num_threads(1)
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "samples": SAMPLES, "repeats": REPEATS, "results": []}
    with tempfile.TemporaryDirectory(prefix="oa-gather-") as folder:
        cases = (INDEX_SELECT_CASES if args.index_select else COLUMN_CASES if args.column_sweep
                 else BOUNDARY_CASES if args.boundary_sweep else CASES)
        for row in benchmark(torch, Path(folder), cases, args.inductor, compact=args.index_select):
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(row["op"], row["input"], {name: round(x["median"], 2) for name, x in row["gpu_us"].items()},
                  flush=True)
