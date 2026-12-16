"""Verify and compare FP32 index reductions with paired A100 CUDA graphs."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import tempfile

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from exp.triton_parity.a100_review.bench_conv_gradients import compile_launch
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_arg_extreme import arg_geometry, arg_partial_shape, split_arg_reduction


CASES = (
    ((1, 32769), -1), ((3, 128257), -1), ((32, 32768), -1),
    ((512, 4097), -1), ((257, 513), -1), ((4, 67, 97), 1),
    ((129, 31), 0), ((3, 8201), None),
)
CHECK_CASES = CASES + (((), 0), ((1, 1), -1), ((5, 8), -1), ((129, 256), -1),
                       ((6, 2049), -1), ((2, 11, 4), -2), ((33, 6), 0), ((128, 8193), -1))


def eager_max(source, result, dim):
    return torch_arg(source, result, dim, maximum=True)


def torch_arg(source, result, dim, *, maximum):
    import torch

    return (torch.argmax if maximum else torch.argmin)(source, dim=dim, out=result)


def native_graph(resources, root, driver, stream, source, result, dim, op, repeats,
                 *, emitter=emit_kernel, split_shape=arg_partial_shape, label="native"):
    fibers, width, stride, dims = arg_geometry(source.shape, dim, False)
    spec = {"shape": list(source.shape)}
    out = {"shape": list(dims), "dtype": "i64"}
    attrs = {"dim": dim, "keepdim": False}
    if split_arg_reduction(fibers, width, stride):
        shape = split_shape(fibers, width)
        winners = source.new_empty(shape, dtype=result.dtype)
        temp = {"shape": list(shape), "dtype": "i64"}
        stages = [(emitter(op + "_partials", [spec], temp, attrs), (source, winners)),
                  (emitter("arg_extreme_finish", [temp], out, {"width": width}), (winners, result))]
    else:
        stages = [(emitter(op, [spec], out, attrs), (source, result))]
    launches = [compile_launch(root, resources, driver, kernel, arguments, f"{label}_{op}")
                for kernel, arguments in stages]
    graph, executable, _ = driver.kernel_graph(launches * repeats)
    def release():
        driver.destroy_graph(graph, executable)
        stages.clear()

    resources.callback(release)
    def replay():
        driver.launch_graph(executable, stream)

    return replay, [{"op": kernel.op, **kernel.launch} for kernel, _ in stages]


def _make_values(torch, shape, exceptional):
    values = torch.randint(-200, 201, shape).float()
    flat = values.flatten()
    if exceptional:
        flat[9::113] = float("nan")
        flat[10::113] = -float("nan")
        flat[21::211] = float("inf")
        flat[44::307] = float("-inf")
        flat[7::41] = -0.0
        if shape == (5, 8):
            values[0].zero_()
            values[0, ::2] = -0.0
            values[1].fill_(float("-inf"))
            values[2].fill_(float("inf"))
    return values


def benchmark(torch, root, *, check_only=False, inductor=False, triton=False, baseline=None):
    if triton:
        from exp.triton_parity.a100_review.arg_extreme_triton import select

    torch.empty(1, device="cuda")
    driver, stream = Driver(), torch.cuda.current_stream().cuda_stream
    if inductor:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, len(CASES) + 1)
        inductor_argmax = torch.compile(eager_max, fullgraph=True, dynamic=False)
    for index, (shape, dim) in enumerate(CHECK_CASES if check_only else CASES):
        case_root = root / str(index)
        case_root.mkdir()
        fibers, width, stride, out_shape = arg_geometry(shape, dim, False)
        cpu = _make_values(torch, shape, exceptional=check_only)
        # Exercise ordinary contiguous tensors with shifted allocations.
        storage = torch.empty(cpu.numel() + 2, dtype=cpu.dtype, device="cuda")
        source = storage[1:-1].reshape(cpu.shape)
        source.copy_(cpu)
        guard = torch.full((fibers + 2,), -17, dtype=torch.int64, device="cuda")
        output = guard[1:-1].reshape(out_shape)
        for maximum in ((True, False) if check_only else (True,)):
            op = "argmax" if maximum else "argmin"
            expect = getattr(torch, op)(cpu, dim=dim)
            with ExitStack() as resources:
                native, schedule = native_graph(resources, case_root, driver, stream, source, output,
                                                dim, op, repeats=1 if check_only else REPEATS)
                calls = {"openassembler": native}
                if not check_only:
                    if baseline is not None:
                        calls["openassembler_initial"], _ = native_graph(
                            resources, case_root, driver, stream, source, output, dim, op, REPEATS,
                            emitter=baseline.emit_arg_extreme, split_shape=baseline.arg_partial_shape, label="initial")
                    eager_graph, _ = capture(torch, partial(eager_max, source, output, dim))
                    calls["pytorch"] = eager_graph.replay
                    if inductor:
                        graph, _ = capture(torch, partial(inductor_argmax, source, output, dim))
                        calls["inductor"] = graph.replay
                    if triton:
                        work = (output.new_empty((fibers, (width + 1023) // 1024))
                                if split_arg_reduction(fibers, width, stride) else None)
                        triton_graph, _ = capture(torch, partial(select, source, output, work,
                                                                 fibers, width, stride, True))
                        calls["triton"] = triton_graph.replay
                exact = {}
                for name, call in calls.items():
                    output.fill_(-1)
                    call()
                    torch.cuda.synchronize()
                    exact[name] = torch.equal(output.cpu(), expect)
                    if not exact[name] or guard[0].item() != -17 or guard[-1].item() != -17:
                        raise RuntimeError(f"{name} {op} on {shape}, dim {dim} failed exact or bounds checks")
                row = {"op": op, "input_shape": list(shape), "dim": dim, "exact": exact, "schedule": schedule}
                if check_only:
                    tail = torch.zeros_like(cpu)
                    last = tail.reshape(-1)[-1] if dim is None or not shape else tail.select(dim, -1)
                    last.fill_(1 if maximum else -1)
                    source.copy_(tail)
                    output.fill_(-1)
                    native()
                    torch.cuda.synchronize()
                    row["exact_tail"] = torch.equal(output.cpu(), getattr(torch, op)(tail, dim=dim))
                    if not row["exact_tail"] or guard[0].item() != -17 or guard[-1].item() != -17:
                        raise RuntimeError(f"{op} on {shape}, dim {dim} failed with the winning value at the last index")
                    source.copy_(cpu)
                else:
                    row["gpu_us"], row["sample_orders"] = measure(torch, calls, graph=True)
                yield row


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--triton", action="store_true")
    parser.add_argument("--baseline", type=Path, help="path to an earlier kernels_arg_extreme.py for paired timing")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = None
    if args.baseline:
        from importlib.util import module_from_spec, spec_from_file_location

        spec = spec_from_file_location("openassembler.modelfront.arg_extreme_baseline", args.baseline)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        baseline = module
    torch.manual_seed(43)
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "samples": SAMPLES,
              "repeats": REPEATS, "check_only": args.check_only, "results": []}
    with tempfile.TemporaryDirectory(prefix="oa-arg-index-") as folder:
        for row in benchmark(torch, Path(folder), check_only=args.check_only,
                             inductor=args.inductor, triton=args.triton, baseline=baseline):
            print(row["op"], row["input_shape"], row["dim"], row["exact"], flush=True)
            report["results"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
