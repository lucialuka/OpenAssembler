#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

// Complex multiplication helper using fused multiply-add on float2 (x=real, y=imag)
__device__ __forceinline__ float2 cmul_add(float2 acc, float2 a, float2 b) {
    acc.x = fmaf(a.x, b.x, fmaf(-a.y, b.y, acc.x));
    acc.y = fmaf(a.x, b.y, fmaf(a.y, b.x, acc.y));
    return acc;
}

__device__ __forceinline__ float2 cmul_conj_b_add(float2 acc, float2 a, float2 b) {
    // acc += a * conj(b)
    acc.x = fmaf(a.x, b.x, fmaf(a.y, b.y, acc.x));
    acc.y = fmaf(a.y, b.x, fmaf(-a.x, b.y, acc.y));
    return acc;
}

__device__ __forceinline__ float2 cmul_conj_a_add(float2 acc, float2 a, float2 b) {
    // acc += conj(a) * b
    acc.x = fmaf(a.x, b.x, fmaf(a.y, b.y, acc.x));
    acc.y = fmaf(a.x, b.y, fmaf(-a.y, b.x, acc.y));
    return acc;
}

// Fused 3D Spectral Mode Contraction Forward Kernel:
//   out[b, o, m] = sum_{i=0}^{C_in - 1} x[b, i, m] * w[i, o, m]
// where m indexes flattened 3D Fourier modes (Mx * My * Mz).
// Each thread block handles one (batch, mode) slice, caching x[b, :, m] in shared memory.
__global__ void spectral_conv3d_fwd_kernel(
    const float2* __restrict__ x,   // [B, C_in, M]
    const float2* __restrict__ w,   // [C_in, C_out, M]
    float2* __restrict__ out,       // [B, C_out, M]
    int B,
    int C_in,
    int C_out,
    int M
) {
    extern __shared__ float2 x_smem[];  // [C_in]
    const int bm = blockIdx.x;
    const int b = bm / M;
    const int m = bm % M;
    if (b >= B) return;

    // Load all input channel complex amplitudes for mode m into shared memory
    for (int i = threadIdx.x; i < C_in; i += blockDim.x) {
        x_smem[i] = x[(b * C_in + i) * M + m];
    }
    __syncthreads();

    // Compute each output channel complex dot product against mode weight column
    for (int o = threadIdx.x; o < C_out; o += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int i = 0; i < C_in; ++i) {
            const float2 w_val = w[(i * C_out + o) * M + m];
            acc = cmul_add(acc, x_smem[i], w_val);
        }
        out[(b * C_out + o) * M + m] = acc;
    }
}

// Analytical Wirtinger Backward wrt x: grad_x[b, i, m] = sum_o grad_out[b, o, m] * conj(w[i, o, m])
__global__ void spectral_conv3d_bwd_x_kernel(
    const float2* __restrict__ grad_out,  // [B, C_out, M]
    const float2* __restrict__ w,         // [C_in, C_out, M]
    float2* __restrict__ grad_x,          // [B, C_in, M]
    int B,
    int C_in,
    int C_out,
    int M
) {
    extern __shared__ float2 go_smem[];  // [C_out]
    const int bm = blockIdx.x;
    const int b = bm / M;
    const int m = bm % M;
    if (b >= B) return;

    for (int o = threadIdx.x; o < C_out; o += blockDim.x) {
        go_smem[o] = grad_out[(b * C_out + o) * M + m];
    }
    __syncthreads();

    for (int i = threadIdx.x; i < C_in; i += blockDim.x) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int o = 0; o < C_out; ++o) {
            const float2 w_val = w[(i * C_out + o) * M + m];
            acc = cmul_conj_b_add(acc, go_smem[o], w_val);
        }
        grad_x[(b * C_in + i) * M + m] = acc;
    }
}

// Analytical Wirtinger Backward wrt w: grad_w[i, o, m] = sum_b conj(x[b, i, m]) * grad_out[b, o, m]
__global__ void spectral_conv3d_bwd_w_kernel(
    const float2* __restrict__ x,         // [B, C_in, M]
    const float2* __restrict__ grad_out,  // [B, C_out, M]
    float2* __restrict__ grad_w,          // [C_in, C_out, M]
    int B,
    int C_in,
    int C_out,
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C_in * C_out * M;
    if (idx >= total) return;

    const int m = idx % M;
    const int io = idx / M;
    const int o = io % C_out;
    const int i = io / C_out;

    float2 acc = make_float2(0.0f, 0.0f);
    for (int b = 0; b < B; ++b) {
        const float2 x_val = x[(b * C_in + i) * M + m];
        const float2 go_val = grad_out[(b * C_out + o) * M + m];
        acc = cmul_conj_a_add(acc, x_val, go_val);
    }
    grad_w[idx] = acc;
}

}  // namespace

torch::Tensor spectral_conv3d_forward(torch::Tensor x_real_view, torch::Tensor w_real_view) {
    // x_real_view: [B, C_in, M, 2], w_real_view: [C_in, C_out, M, 2]
    TORCH_CHECK(x_real_view.is_cuda() && w_real_view.is_cuda(), "Tensors must be CUDA");
    const int B = x_real_view.size(0);
    const int C_in = x_real_view.size(1);
    const int M = x_real_view.size(2);
    const int C_out = w_real_view.size(1);

    auto out = torch::empty({B, C_out, M, 2}, x_real_view.options());
    const int threads = min(256, max(32, C_out));
    const size_t smem = static_cast<size_t>(C_in) * sizeof(float2);

    spectral_conv3d_fwd_kernel<<<B * M, threads, smem>>>(
        reinterpret_cast<const float2*>(x_real_view.data_ptr<float>()),
        reinterpret_cast<const float2*>(w_real_view.data_ptr<float>()),
        reinterpret_cast<float2*>(out.data_ptr<float>()),
        B, C_in, C_out, M
    );
    return out;
}

std::vector<torch::Tensor> spectral_conv3d_backward(
    torch::Tensor grad_out_real,
    torch::Tensor x_real,
    torch::Tensor w_real
) {
    const int B = x_real.size(0);
    const int C_in = x_real.size(1);
    const int M = x_real.size(2);
    const int C_out = w_real.size(1);

    auto grad_x = torch::empty_like(x_real);
    auto grad_w = torch::empty_like(w_real);

    const int threads_x = min(256, max(32, C_in));
    spectral_conv3d_bwd_x_kernel<<<B * M, threads_x, static_cast<size_t>(C_out) * sizeof(float2)>>>(
        reinterpret_cast<const float2*>(grad_out_real.data_ptr<float>()),
        reinterpret_cast<const float2*>(w_real.data_ptr<float>()),
        reinterpret_cast<float2*>(grad_x.data_ptr<float>()),
        B, C_in, C_out, M
    );

    const int total_w = C_in * C_out * M;
    const int threads_w = 256;
    spectral_conv3d_bwd_w_kernel<<<(total_w + threads_w - 1) / threads_w, threads_w>>>(
        reinterpret_cast<const float2*>(x_real.data_ptr<float>()),
        reinterpret_cast<const float2*>(grad_out_real.data_ptr<float>()),
        reinterpret_cast<float2*>(grad_w.data_ptr<float>()),
        B, C_in, C_out, M
    );
    return {grad_x, grad_w};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &spectral_conv3d_forward, "Fused Complex 3D Spectral Contraction Forward (CUDA)");
    m.def("backward", &spectral_conv3d_backward, "Fused Complex 3D Spectral Contraction Backward (CUDA)");
}
