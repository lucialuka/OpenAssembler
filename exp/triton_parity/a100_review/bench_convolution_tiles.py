"""Measure SM80 convolution tiles and wide LayerNorm CTA sizes on an A100."""

import argparse
import ctypes
from dataclasses import replace
import json
from pathlib import Path
import random
import statistics
import tempfile


REPETITIONS = 40
SAMPLES = 9
WARMUPS = 3
MOBILENET_SHAPES = (("small", 4, 16, 32), ("standard", 8, 32, 64), ("large", 16, 48, 96))
NEARBY_SHAPES = (
    ("narrow8", 8, 24, 72), ("wide8", 8, 40, 72), ("width80", 12, 40, 80),
    ("width80b16", 16, 40, 80), ("width104", 16, 56, 104), ("width96b24", 24, 48, 96),
    ("width64b16", 16, 64, 64),
)


def benchmark(root: Path, shapes=MOBILENET_SHAPES) -> dict:
    import torch
    from openassembler.build import Options, compile_paths
    from openassembler.gpu.cuda_driver import Driver
    from openassembler.modelfront.kernels import emit_kernel
    from openassembler.modelfront.kernels_conv import implicit_gemm
    from openassembler.modelfront.kernels_general import wide_rows

    torch.manual_seed(11)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    torch.empty(1, device="cuda")
    driver = Driver()
    rng = random.Random(11)
    outputs = []
    cases = []
    for scale, batch, channels, size in shapes:
        for stage in range(3):
            spatial = size // (2 if stage < 2 else 4)
            in_ch = (3, channels, 2 * channels)[stage]
            out_ch = (channels, 2 * channels, 4 * channels)[stage]
            taps, stride, pad = (3, 2, 1) if stage == 0 else (1, 1, 0)
            x = torch.randn((batch, in_ch, spatial * stride, spatial * stride)) * 0.25
            w = torch.randn((out_ch, in_ch, taps, taps)) * 0.25
            shape = (batch, out_ch, spatial, spatial)
            attrs = {"stride": [stride] * 2, "padding": [pad] * 2, "dilation": [1, 1]}
            kernel = emit_kernel("conv2d", [{"shape": list(t.shape)} for t in (x, w)],
                                 {"shape": list(shape)}, attrs)
            expected = torch.nn.functional.conv2d(x, w, stride=stride, padding=pad)
            candidates = {"current": kernel}
            candidates.update({tile: implicit_gemm(kernel, tile) for tile in ("32x32", "64x64", "128x128")})
            cases.append((f"{scale}-conv-{stage}", (x, w), expected, candidates))
        for stage in (1, 2):
            spatial = size // (2 if stage == 1 else 4)
            groups = 4 if stage == 1 else 8
            shape = (batch, groups, channels // 2 * spatial**2)
            if shape[-1] <= 1024:
                continue
            x = torch.randn(shape) * 0.25
            kernel = emit_kernel("layernorm", [{"shape": list(shape)}], {"shape": list(shape)}, {"epsilon": 1e-5})
            expected = torch.nn.functional.layer_norm(x, (shape[-1],))
            candidates = {"current": kernel}
            candidates.update({str(threads): wide_rows(kernel, epsilon=1e-5, threads=threads)
                               for threads in (128, 256, 1024)})
            cases.append((f"{scale}-norm-{stage}", (x,), expected, candidates))

    for case, inputs, expected, candidates in cases:
        gpu_inputs = [t.cuda() for t in inputs]
        gpu_out = torch.empty_like(expected, device="cuda")
        args = [ctypes.c_uint64(t.data_ptr()) for t in (*gpu_inputs, gpu_out)]
        params = (ctypes.c_void_p * len(args))(
            *(ctypes.cast(ctypes.pointer(arg), ctypes.c_void_p) for arg in args))
        stream = torch.cuda.current_stream().cuda_stream
        builds, measured = {}, {}
        for arm, kernel in candidates.items():
            name = kernel.name + "_" + arm.replace("x", "_")
            kernel = replace(kernel, name=name, ptx=kernel.ptx.replace(kernel.name, name))
            source = root / (name + ".ptx")
            target = root / name
            source.write_text(".version 8.7\n.target sm_80\n.address_size 64\n" + kernel.ptx)
            assert compile_paths(source, target, Options(no_sass=True)).rc == 0
            mod = driver.load((target / "cubin" / (name + ".cubin")).read_bytes())
            fn = driver.function(mod, name)
            for _ in range(WARMUPS):
                driver.launch(fn, kernel.grid, (kernel.threads, 1, 1), args)
            torch.testing.assert_close(gpu_out.cpu(), expected, rtol=2e-4, atol=1e-5)
            launch = (fn, kernel.grid, kernel.threads, 0, params)
            graph, exec_graph, _ = driver.kernel_graph([launch] * REPETITIONS)
            driver.launch_graph(exec_graph, stream)
            torch.cuda.synchronize()
            builds[arm] = (mod, graph, exec_graph)
            measured[arm] = []
        orders = []
        for _ in range(SAMPLES):
            order = list(builds)
            rng.shuffle(order)
            orders.append(order)
            for arm in order:
                _, _, exec_graph = builds[arm]
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                driver.launch_graph(exec_graph, stream)
                stop.record()
                stop.synchronize()
                measured[arm].append(start.elapsed_time(stop) * 1000 / REPETITIONS)
        for mod, graph, exec_graph in builds.values():
            driver.destroy_graph(graph, exec_graph)
            driver.unload(mod)
        record = {"case": case, "inputs": [list(t.shape) for t in inputs],
                  "output": list(expected.shape), "order": orders,
                  "timing_gpu_us": {arm: {"median": statistics.median(times), "samples": times}
                                    for arm, times in measured.items()}}
        outputs.append(record)
        print("OA_TILE_RESULT " + json.dumps(record), flush=True)
    return {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "repetitions_per_graph": REPETITIONS, "samples": SAMPLES, "warmups": WARMUPS, "cases": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nearby", action="store_true", help="test additional nearby batch, channel and image sizes")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="oa-convolution-tiles-") as workspace:
        result = benchmark(Path(workspace), NEARBY_SHAPES if args.nearby else MOBILENET_SHAPES)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
