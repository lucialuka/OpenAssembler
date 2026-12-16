"""Paired CUDA graph timings for deterministic FP32 MSE forward reductions."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import triton
import triton.language as tl

from exp.triton_parity.a100_review.bench_bf16 import REPEATS, SAMPLES, capture, measure
from exp.triton_parity.a100_review.bench_conv_gradients import compile_launch
from exp.triton_parity.a100_review.bench_selected_linear import graph_replay, spec
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_mse import mse_partial_spec, use_parallel_mse


CASES = [(4096, 0, 0), (16384, 0, 0), (65536, 0, 0), (65793, 0, 0), (65793, 1, 3),
         (262144, 0, 0), (1048576, 0, 0), (4194304, 0, 0)]


@triton.jit
def triton_partials(pred, target, out, count: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    delta = tl.load(pred + index, index < count, other=0.0) - tl.load(target + index, index < count, other=0.0)
    tl.store(out + tl.program_id(0), tl.sum(delta * delta, axis=0))


@triton.jit
def triton_finish(parts, out, tile_count: tl.constexpr, block: tl.constexpr, scale: tl.constexpr):
    index = tl.arange(0, block)
    value = tl.load(parts + index, index < tile_count, other=0.0)
    tl.store(out, tl.sum(value, axis=0) * scale)


def benchmark(torch, root, *, compare_triton):
    torch.manual_seed(71)
    torch.empty(1, device="cuda")
    driver = Driver()
    stream = torch.cuda.current_stream().cuda_stream
    inductor = torch.compile(torch.nn.functional.mse_loss, fullgraph=True, dynamic=False)
    for count, pred_offset, target_offset in CASES:
        prediction = (torch.randn(count + pred_offset, device="cuda") / 8)[pred_offset:]
        target = (torch.randn(count + target_offset, device="cuda") / 8)[target_offset:]
        inputs = (prediction, target)
        reference = (prediction.double() - target.double()).square().mean().float()
        legacy, tiled = [torch.empty((), device="cuda") for _ in range(2)]
        partial_spec = mse_partial_spec(count)
        partials = torch.empty(partial_spec["shape"], device="cuda")
        contract = [spec(x) for x in inputs]
        with ExitStack() as resources:
            def launch(op, specs, output, values, attrs=None):
                kernel = emit_kernel(op, specs, spec(output), attrs)
                return compile_launch(root, resources, driver, kernel, (*values, output), "mse")

            old_step = launch("mse", contract, legacy, inputs)
            baseline = graph_replay(driver, resources, [old_step], stream)
            runs = {"oa_single_block": baseline}
            outputs = {"oa_single_block": legacy}
            if use_parallel_mse(contract[0]):
                stages = [launch("mse_partials", contract, partials, inputs),
                          launch("mse_finish", [partial_spec], tiled, (partials,), {"count": count})]
                runs["oa_tiled"] = graph_replay(driver, resources, stages, stream)
                outputs["oa_tiled"] = tiled

            vendor, vendor_outputs = capture(torch, lambda: inductor(*inputs))
            runs["inductor"] = vendor.replay
            outputs["inductor"] = vendor_outputs[-1]
            if compare_triton:
                captured_buffers = {}
                for tile in (1024, 2048):
                    tile_count = (count + tile - 1) // tile
                    scratch = torch.empty(tile_count, device="cuda")
                    output = torch.empty((), device="cuda")
                    label = f"triton_{tile}"

                    def triton_call(tile=tile, tile_count=tile_count, scratch=scratch, output=output):
                        triton_partials[(tile_count,)](*inputs, scratch, count, tile, num_warps=4, enable_fp_fusion=False)
                        triton_finish[(1,)](scratch, output, tile_count, 1 << (tile_count - 1).bit_length(), 1 / count)
                        return scratch, output

                    graph, triton_outputs = capture(torch, triton_call)
                    runs[label] = graph.replay
                    captured_buffers[label] = triton_outputs[-1]
                    outputs[label] = captured_buffers[label][1]

            for replay in runs.values():
                replay()
            torch.cuda.synchronize()
            for name, value in outputs.items():
                torch.testing.assert_close(value, reference, atol=0, rtol=2e-6,
                                           msg=lambda message: f"{name}, {count} elements: {message}")
            errors = {name: ((value - reference).abs() / reference).item() for name, value in outputs.items()}
            timings, orders = measure(torch, runs, graph=True)
        yield {"elements": count, "offsets": [pred_offset, target_offset], "gpu_us": timings,
               "relative_error": errors, "sample_orders": orders}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triton", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "samples": SAMPLES, "repeats": REPEATS, "results": []}
    with TemporaryDirectory(prefix="oa-mse-benchmark-") as directory:
        for case in benchmark(torch, Path(directory), compare_triton=args.triton):
            report["results"].append(case)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(case["elements"], case["offsets"],
                  {name: round(value["median"], 2) for name, value in case["gpu_us"].items()}, flush=True)
