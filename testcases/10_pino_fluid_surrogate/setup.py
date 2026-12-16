import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="pino_fluid_kernels",
    version="1.0.0",
    ext_modules=[
        CUDAExtension(
            name="fused_spectral_conv3d_cuda",
            sources=[os.path.join("kernels", "fused_spectral_conv3d.cu")],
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
