"""PyTorch CUDA extension (.cu) host isolation, stub headers, build.py, and line preservation."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from openassembler import build, oracle, project
from openassembler.cppfront import (
    PYTORCH_STUB_HEADERS,
    CppFrontendError,
    compile_to_ptx_module,
    isolate_host_blocks,
)

needs_oracle = pytest.mark.skipif(
    not (oracle.available("nvcc") and oracle.available("ptxas")),
    reason="needs the CUDA toolkit (nvcc + ptxas): env/fetch_cuda.sh",
)

PYTORCH_EXT_CU = """#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

__device__ float dev_square(float v) {
    return v * v;
}

extern "C" __global__ void ext_scale_shift(
    const float* __restrict__ x,
    float* __restrict__ out,
    float scale,
    float shift,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = dev_square(x[i]) * scale + shift;
    }
}

at::Tensor launch_scale_shift(at::Tensor x, float scale, float shift) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    auto out = at::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "ext_scale_shift", ([&] {
        ext_scale_shift<<<blocks, threads>>>(
            x.data_ptr<float>(),
            out.data_ptr<float>(),
            scale,
            shift,
            n
        );
    }));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scale_shift", &launch_scale_shift, "Scale and shift");
}
"""


def test_isolate_host_blocks_and_extension_detection():
    details = project.pytorch_extension_details(PYTORCH_EXT_CU)
    assert details["is_pytorch_extension"] is True
    assert "torch/extension.h" in details["includes"]
    assert "ATen/ATen.h" in details["includes"]
    assert "c10/cuda/CUDAStream.h" in details["includes"]
    assert "<<<...>>>" in details["host_constructs"]
    assert "PYBIND11_MODULE" in details["host_constructs"]
    assert "torch/extension.h" in PYTORCH_STUB_HEADERS
    assert "pybind11/pybind11.h" in PYTORCH_STUB_HEADERS

    isolated, masked = isolate_host_blocks(PYTORCH_EXT_CU, "fused.cu")
    assert len(masked) == 2
    assert '#line 1 "fused.cu"' in isolated
    assert "#if 0 /* openassembler: host PyTorch/pybind block isolated */" in isolated
    # Device and global functions must never be masked
    assert "__device__ float dev_square" in isolated
    assert 'extern "C" __global__ void ext_scale_shift' in isolated
    # Masked blocks cover launch_scale_shift and PYBIND11_MODULE
    headers = " | ".join(b["header"] for b in masked)
    assert "launch_scale_shift" in headers
    assert "PYBIND11_MODULE" in headers


@pytest.mark.oracle
@needs_oracle
def test_pytorch_extension_cu_compiles_via_cppfront_and_build():
    oracle.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oa_cpp_ext_", dir=oracle.SCRATCH) as tmp:
        work = Path(tmp)
        src = work / "fused_ext.cu"
        out = work / "output"
        src.write_text(PYTORCH_EXT_CU)

        ptx, names = compile_to_ptx_module(src, arch="sm_80")
        assert names == ["ext_scale_shift"]
        assert ".visible .entry ext_scale_shift" in ptx

        res = build.compile_paths(src, out, build.Options(arch="sm_80", opt_level="opt"), None)
        assert res.rc == 0
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["entries"][0]["kernels"][0]["name"] == "ext_scale_shift"
        assert manifest["entries"][0]["kernels"][0]["compiled_by"] == "openassembler"
        cubin = out / manifest["entries"][0]["cubin"]
        assert cubin.is_file() and cubin.read_bytes().startswith(b"\x7fELF")


@pytest.mark.oracle
@needs_oracle
def test_model_custom_kernel_binds_stable_anonymous_cuda_entry(tmp_path):
    from openassembler.modelfront.custom import compile_kernel
    from openassembler.ops import CustomOp

    source = PYTORCH_EXT_CU.replace('extern "C" __global__', 'namespace {\n__global__')
    source = source.replace("float scale,\n", "float scale, // affine multiplier\n")
    source = source.replace('\nat::Tensor launch_scale_shift', '''
__global__ void another_kernel(float* out) { out[0] = 1.0f; }
}

at::Tensor launch_scale_shift''')
    (tmp_path / "extension.cu").write_text(source)
    op = CustomOp(lambda x: x, "extension.cu:ext_scale_shift")
    first = compile_kernel(op, tmp_path)
    second = compile_kernel(op, tmp_path)
    assert first == second
    assert first["param_names"] == ["x", "out", "scale", "shift", "n"]
    assert "_GLOBAL__N__" not in first["ptx"]
    assert "another_kernel" not in first["ptx"]


@pytest.mark.oracle
@needs_oracle
def test_pytorch_extension_device_and_global_errors_keep_original_line_numbers():
    bad_cu = (
        "#include <torch/extension.h>\n"
        "\n"
        "torch::Tensor host_wrapper(torch::Tensor x) {\n"
        "    TORCH_CHECK(x.is_cuda(), \"cuda\");\n"
        "    return x;\n"
        "}\n"
        "\n"
        "__device__ float helper_bad(float v) {\n"
        "    return undefined_device_symbol + v;\n"   # line 9
        "}\n"
        "\n"
        "extern \"C\" __global__ void k_bad(float* out) {\n"
        "    out[0] = helper_bad(1.0f);\n"
        "}\n"
    )
    oracle.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oa_cpp_err_", dir=oracle.SCRATCH) as tmp:
        work = Path(tmp)
        src = work / "bad_ext.cu"
        src.write_text(bad_cu)
        with pytest.raises(CppFrontendError) as caught:
            compile_to_ptx_module(src, arch="sm_80")
        msg = str(caught.value)
        assert "bad_ext.cu" in msg
        assert "(9)" in msg or ":9:" in msg
