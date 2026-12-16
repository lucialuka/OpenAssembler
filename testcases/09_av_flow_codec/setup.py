import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="av_flow_codec_kernels",
    version="0.9.0",
    ext_modules=[
        CUDAExtension(
            name="fused_rvq_lookup_cuda",
            sources=[os.path.join("kernels", "fused_rvq_lookup.cu")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_80,code=sm_80",
                    "-gencode=arch=compute_90,code=sm_90",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
