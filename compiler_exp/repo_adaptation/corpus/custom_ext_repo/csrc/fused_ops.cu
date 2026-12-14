#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void scale_shift_kernel(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    float* __restrict__ out,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int c = idx % cols;
        out[idx] = x[idx] * scale[c] + shift[c];
    }
}

extern "C" __global__ void split_act_fwd_kernel(
    const float* __restrict__ x,
    float* __restrict__ pos_out,
    float* __restrict__ neg_out,
    int numel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float v = x[idx];
        pos_out[idx] = v > 0.0f ? v : 0.0f;
        neg_out[idx] = v < 0.0f ? -v : 0.0f;
    }
}

extern "C" __global__ void split_act_bwd_kernel(
    const float* __restrict__ dpos,
    const float* __restrict__ dneg,
    const float* __restrict__ x,
    float* __restrict__ dx,
    int numel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float v = x[idx];
        float g = 0.0f;
        if (v > 0.0f) {
            g += dpos[idx];
        } else if (v < 0.0f) {
            g -= dneg[idx];
        }
        dx[idx] = g;
    }
}

torch::Tensor scale_shift_cuda(torch::Tensor x, torch::Tensor scale, torch::Tensor shift) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    auto out = torch::empty_like(x);
    int rows = static_cast<int>(x.size(0));
    int cols = static_cast<int>(x.size(1));
    int total = rows * cols;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "scale_shift_cuda", ([&] {
        scale_shift_kernel<<<blocks, threads>>>(
            x.data_ptr<float>(),
            scale.data_ptr<float>(),
            shift.data_ptr<float>(),
            out.data_ptr<float>(),
            rows,
            cols
        );
    }));
    return out;
}

std::vector<torch::Tensor> split_act_cuda(torch::Tensor x) {
    auto pos_out = torch::empty_like(x);
    auto neg_out = torch::empty_like(x);
    int numel = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = (numel + threads - 1) / threads;
    split_act_fwd_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        pos_out.data_ptr<float>(),
        neg_out.data_ptr<float>(),
        numel
    );
    return {pos_out, neg_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scale_shift", &scale_shift_cuda, "Scale and shift (CUDA)");
    m.def("split_act", &split_act_cuda, "Split ReLU activation (CUDA)");
}
