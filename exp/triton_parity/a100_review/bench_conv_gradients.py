"""Compare saved and current FP32 convolution gradient policies on A100."""
import argparse
from contextlib import ExitStack
import ctypes
import json
from pathlib import Path
import random
import statistics
import tempfile

from exp.triton_parity.a100_review.bench_dense_fp32 import torch_graph
from openassembler.build import Options, compile_paths
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_conv import input_gradient_tile, weight_gradient_policy, weight_gradient_splits


REPETITIONS = 16
SAMPLES = 9
# batch, input/output channels, image height/width, filter, stride, padding, groups
CASES = {
    "cnn_energy_dense": (16, 64, 64, 64, 64, 3, 1, 1, 1),
    "cnn_energy_stem": (16, 3, 64, 64, 64, 3, 1, 1, 1),
    "dense_tail": (7, 40, 80, 47, 59, 3, 1, 1, 1),
    "wide_dense": (8, 96, 128, 48, 52, 3, 1, 1, 1),
    "mobilenet_pointwise": (16, 48, 96, 48, 48, 1, 1, 0, 1),
    "mobilenet_depthwise": (16, 48, 48, 48, 48, 3, 1, 1, 48),
    "mobilenet_stem": (16, 3, 48, 96, 96, 3, 2, 1, 1),
    "depthwise_tail": (8, 37, 37, 23, 27, 3, 2, 1, 37),
}


def spec(tensor):
    return {"shape": list(tensor.shape)}


def compile_launch(root, resources, driver, kernel, tensors, label):
    name = kernel.name + "_" + label
    source, out = root / (name + ".ptx"), root / name
    source.write_text(".version 8.7\n.target sm_80\n.address_size 64\n" + kernel.ptx.replace(kernel.name, name))
    if compile_paths(source, out, Options(no_sass=True)).rc:
        raise RuntimeError(f"could not compile {name}")
    module = driver.load((out / "cubin" / (name + ".cubin")).read_bytes())
    resources.callback(driver.unload, module)
    params = (ctypes.c_void_p * len(tensors))()
    params.values = [ctypes.c_uint64(t.data_ptr()) for t in tensors]
    for index, value in enumerate(params.values):
        params[index] = ctypes.cast(ctypes.pointer(value), ctypes.c_void_p)
    return driver.function(module, name), kernel.grid, kernel.threads, 0, params


def capture_variant(root, resources, driver, stream, name, op, inputs, output, attrs, tile, splits):
    partial = output.new_empty((splits, *output.shape)) if splits > 1 else output
    kernel_attrs = dict(attrs)
    if tile is not None:
        kernel_attrs["gradient_tile"] = tile
    if splits > 1:
        kernel_attrs["splits"] = splits
    kernel = emit_kernel(op, [spec(tensor) for tensor in inputs], spec(partial), kernel_attrs)
    launches = [compile_launch(root, resources, driver, kernel, (*inputs, partial), name)]
    if splits > 1:
        reduction = emit_kernel("sum_to", [spec(partial)], spec(output))
        launches.append(compile_launch(root, resources, driver, reduction, (partial, output), name))
    graph, executable, _ = driver.kernel_graph(launches * REPETITIONS)
    resources.callback(driver.destroy_graph, graph, executable)
    return lambda: driver.launch_graph(executable, stream), partial


def benchmark(root):
    import torch

    torch.manual_seed(43)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.empty(1, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    driver, rng = Driver(), random.Random(43)
    rows = []
    for label, (batch, channels, outputs, h, w, taps, stride, padding, groups) in CASES.items():
        x = torch.randn((batch, channels, h, w), device="cuda") * 0.1
        filters = torch.randn((outputs, channels // groups, taps, taps), device="cuda") * 0.1
        dy = torch.randn_like(torch.nn.functional.conv2d(x, filters, stride=stride, padding=padding, groups=groups)) * 0.1
        attrs = {"stride": [stride, stride], "padding": [padding, padding], "dilation": [1, 1], "groups": groups}

        def vendor_dx():
            return torch.nn.grad.conv2d_input(x.shape, filters, dy, stride=stride, padding=padding, groups=groups)

        def vendor_dw():
            return torch.nn.grad.conv2d_weight(x, filters.shape, dy, stride=stride, padding=padding, groups=groups)

        for op, inputs, vendor, before, selected in (
            ("conv2d_dx", (dy, filters), vendor_dx, (1, None),
             (1, input_gradient_tile(filters.shape, x.shape, attrs))),
            ("conv2d_dw", (dy, x), vendor_dw, (weight_gradient_splits(dy.shape, filters.shape, groups), None),
             weight_gradient_policy(dy.shape, filters.shape, groups)),
        ):
            expected = vendor()
            output = torch.empty_like(expected)
            raw, orders, controls, partials = {}, [], {}, []
            with ExitStack() as resources:
                runs = {}
                for name, (splits, tile) in (("baseline", before), ("selected", selected)):
                    runs[name], partial = capture_variant(root, resources, driver, stream, name, op, inputs,
                                                          output, attrs, tile, splits)
                    partials.append(partial)
                    output.fill_(float("nan"))
                    runs[name]()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output, expected, rtol=3e-4, atol=2e-5)
                    controls[name] = float((output - expected).abs().max())
                    if name == "baseline":
                        baseline = output.clone()
                    elif op == "conv2d_dx":
                        assert torch.equal(baseline, output), f"{label} changed the FP32 input gradient"
                vendor_graph, vendor_outputs = torch_graph(torch, vendor)
                runs["cudnn"] = vendor_graph.replay
                raw = {arm: [] for arm in runs}
                for _ in range(SAMPLES):
                    order = list(runs)
                    rng.shuffle(order)
                    orders.append(order)
                    for arm in order:
                        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        runs[arm]()
                        stop.record()
                        stop.synchronize()
                        raw[arm].append(start.elapsed_time(stop) * 1000 / REPETITIONS)
                del vendor_outputs
            row = {"case": label, "op": op, "inputs": [spec(tensor) for tensor in inputs], "output": spec(output),
                   "attrs": attrs, "before": before, "selected": selected, "max_abs_vs_cudnn": controls,
                   "sample_orders": orders,
                   "gpu_us": {arm: {"median": statistics.median(samples), "raw": samples} for arm, samples in raw.items()}}
            rows.append(row)
            print(json.dumps({"case": label, "op": op, **{arm: timing["median"] for arm, timing in row["gpu_us"].items()}}), flush=True)
    return {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "samples": SAMPLES, "repetitions_per_graph": REPETITIONS, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="oa-conv-gradients-") as folder:
        result = benchmark(Path(folder))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
