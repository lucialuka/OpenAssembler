"""Paired A100 timings for the native dense FP32 forward policy."""
import argparse
from contextlib import ExitStack
import ctypes
import json
from pathlib import Path
import random
import statistics
import tempfile

from openassembler.build import Options, compile_paths
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_conv import dense_forward_tile
from openassembler.modelfront.kernels_general import dense_linear_tile


REPETITIONS = 16
SAMPLES = 9
LINEAR = ((512, 4096, 1024), (512, 1024, 4096), (1024, 1408, 512), (2048, 8192, 512),
          (1040, 1536, 384), (1536, 2049, 1023), (129, 257, 513))
CONVOLUTIONS = ((16, 64, 64, 64, 64), (8, 96, 48, 52, 128))


def workloads(torch, triton):
    from exp.model_perf.whole_stack_source.triton_kernels import linear_anchor

    for m, n, k in LINEAR:
        x, weight = [torch.randn(shape, device="cuda") * 0.125 for shape in ((m, k), (n, k))]
        output = torch.empty((m, n), device="cuda")
        tile = dense_linear_tile(m, n, k)
        policy = {"forward_tile": tile, "vector_loads": k % 16 == 0} if tile else {}

        def vendor():
            return torch.mm(x, weight.T, out=output)

        def triton_ieee():
            linear_anchor[(triton.cdiv(m, 32), triton.cdiv(n, 64))](x, weight, output, m, n, k, num_warps=4)

        yield f"linear_{m}_{n}_{k}", "linear", (x, weight), output, {}, policy, vendor, triton_ieee

    for batch, channels, height, width, outputs in CONVOLUTIONS:
        x, weight = [torch.randn(shape, device="cuda") * 0.125
                     for shape in ((batch, channels, height, width), (outputs, channels, 3, 3))]
        output = torch.empty((batch, outputs, height, width), device="cuda")
        attrs = {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1]}
        tile = dense_forward_tile(batch, outputs, height * width, 9 * channels)
        policy = {"forward_tile": tile} if tile else {}

        def vendor():
            return torch.nn.functional.conv2d(x, weight, padding=1)

        yield f"conv_{batch}_{channels}_{height}_{width}_{outputs}", "conv2d", (x, weight), output, attrs, policy, vendor, None


def native_graph(root, driver, stream, resources, kernel, inputs, output, label):
    name = f"{kernel.name}_{label}"
    path, destination = root / f"{name}.ptx", root / name
    path.write_text(".version 8.7\n.target sm_80\n.address_size 64\n" + kernel.ptx.replace(kernel.name, name))
    if compile_paths(path, destination, Options(no_sass=True)).rc:
        raise RuntimeError(f"could not compile {name}")
    module = driver.load((destination / "cubin" / f"{name}.cubin").read_bytes())
    resources.callback(driver.unload, module)
    function = driver.function(module, name)
    args = [ctypes.c_uint64(tensor.data_ptr()) for tensor in (*inputs, output)]
    params = (ctypes.c_void_p * len(args))(
        *(ctypes.cast(ctypes.pointer(arg), ctypes.c_void_p) for arg in args))
    launch = (function, kernel.grid, kernel.threads, 0, params)
    graph, executable, _ = driver.kernel_graph([launch] * REPETITIONS)
    resources.callback(driver.destroy_graph, graph, executable)
    return lambda: driver.launch_graph(executable, stream)


def torch_graph(torch, call):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    results = []
    with torch.cuda.graph(graph):
        for _ in range(REPETITIONS):
            results.append(call())
    return graph, results


def benchmark(root):
    import torch
    import triton

    torch.manual_seed(77)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.empty(1, device="cuda")
    driver = Driver()
    stream = torch.cuda.current_stream().cuda_stream
    rng = random.Random(77)
    rows = []
    for label, op, inputs, output, attrs, policy, vendor, triton_call in workloads(torch, triton):
        expected = vendor().clone()
        specs = [{"shape": list(value.shape)} for value in inputs]
        result = {"shape": list(output.shape)}
        with ExitStack() as resources:
            variants = {}
            for name, options in (("baseline", attrs), ("selected", {**attrs, **policy})):
                kernel = emit_kernel(op, specs, result, options)
                variants[name] = native_graph(root, driver, stream, resources, kernel, inputs, output, name)
                output.fill_(float("nan"))
                variants[name]()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, rtol=3e-4, atol=3e-5)
                if name == "baseline":
                    before = output.clone()
                else:
                    assert torch.equal(output, before), f"{label} changed the FP32 accumulation result"
            vendor_graph, vendor_results = torch_graph(torch, vendor)
            variants["cublas" if op == "linear" else "cudnn"] = vendor_graph.replay
            if triton_call is not None:
                triton_call()
                torch.testing.assert_close(output, expected, rtol=3e-4, atol=3e-5)
                triton_graph, _ = torch_graph(torch, triton_call)
                variants["triton_ieee"] = triton_graph.replay
            timings = {name: [] for name in variants}
            orders = []
            for _ in range(SAMPLES):
                order = list(variants)
                rng.shuffle(order)
                orders.append(order)
                for name in order:
                    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    variants[name]()
                    stop.record()
                    stop.synchronize()
                    timings[name].append(start.elapsed_time(stop) * 1000 / REPETITIONS)
            del vendor_results
        row = {"case": label, "inputs": specs, "output": result, "policy": policy, "sample_orders": orders,
               "timing_gpu_us": {name: {"median": statistics.median(raw), "raw": raw}
                                 for name, raw in timings.items()}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
            "cuda": torch.version.cuda, "repetitions_per_graph": REPETITIONS, "samples": SAMPLES, "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="oa-dense-fp32-") as workspace:
        result = benchmark(Path(workspace))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
