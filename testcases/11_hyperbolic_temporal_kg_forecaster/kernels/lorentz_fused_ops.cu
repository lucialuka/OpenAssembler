#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr float EPS = 1e-6f;
constexpr float MAX_ACOSH_ARG = 1e5f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Fused Lorentzian squared geodesic distance + attention logit kernel.
// x: [B, D] query on hyperboloid H_K^{D-1} (x_0 = time-like coordinate > 0)
// y: [B, K, D] candidate/neighbor points on H_K^{D-1}
// curvature: scalar > 0 representing |K| (so K = -curvature)
// out_dist: [B, K] geodesic distance d_L(x, y)
// out_inner: [B, K] cached Minkowski inner product <x, y>_L for fast backward
__global__ void lorentz_pairwise_dist_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out_dist,
    float* __restrict__ out_inner,
    int B,
    int K,
    int D,
    float inv_sqrt_c,
    float c
) {
    int b = blockIdx.x;
    int k = blockIdx.y;
    if (b >= B || k >= K) return;

    const float* x_ptr = x + b * D;
    const float* y_ptr = y + (b * K + k) * D;

    float local_dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = x_ptr[d];
        float yv = y_ptr[d];
        // Minkowski bilinear form: -x_0 * y_0 + sum_{i>=1} x_i * y_i
        local_dot += (d == 0) ? (-xv * yv) : (xv * yv);
    }

    // Block-level reduction using warp shuffles + shared memory
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    local_dot = warp_reduce_sum(local_dot);
    if (lane == 0) warp_sums[wid] = local_dot;
    __syncthreads();

    float minkowski = 0.0f;
    if (wid == 0) {
        int num_warps = (blockDim.x + 31) >> 5;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        minkowski = warp_reduce_sum(val);
        if (lane == 0) {
            float arg = fminf(fmaxf(-c * minkowski, 1.0f + EPS), MAX_ACOSH_ARG);
            float dist = inv_sqrt_c * acoshf(arg);
            out_inner[b * K + k] = minkowski;
            out_dist[b * K + k] = dist;
        }
    }
}

// Analytical backward pass for Lorentzian geodesic distance:
// d(d_L)/d(x) = -sqrt(c) / sqrt((c * <x,y>_L)^2 - 1) * J * y
// where J = diag(-1, 1, ..., 1) is the Minkowski metric tensor.
__global__ void lorentz_pairwise_dist_bwd_kernel(
    const float* __restrict__ grad_dist,
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ inner,
    float* __restrict__ grad_x,
    float* __restrict__ grad_y,
    int B,
    int K,
    int D,
    float sqrt_c,
    float c
) {
    int b = blockIdx.x;
    int k = blockIdx.y;
    if (b >= B || k >= K) return;

    float g_out = grad_dist[b * K + k];
    float minkowski = inner[b * K + k];
    float arg = fminf(fmaxf(-c * minkowski, 1.0f + EPS), MAX_ACOSH_ARG);
    float denom = sqrtf(fmaxf(arg * arg - 1.0f, EPS));
    float scale = -g_out * sqrt_c / denom;

    const float* x_ptr = x + b * D;
    const float* y_ptr = y + (b * K + k) * D;
    float* gx_ptr = grad_x + b * D;
    float* gy_ptr = grad_y + (b * K + k) * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float metric_sign = (d == 0) ? -1.0f : 1.0f;
        float dy = scale * metric_sign * x_ptr[d];
        float dx = scale * metric_sign * y_ptr[d];
        gy_ptr[d] = dy;
        atomicAdd(gx_ptr + d, dx);
    }
}

}  // namespace

std::vector<torch::Tensor> lorentz_pairwise_dist_fwd(
    torch::Tensor x,
    torch::Tensor y,
    float curvature_abs
) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && y.dim() == 3, "Expected x [B, D] and y [B, K, D]");

    int B = x.size(0);
    int K = y.size(1);
    int D = x.size(1);

    auto out_dist = torch::empty({B, K}, x.options());
    auto out_inner = torch::empty({B, K}, x.options());

    dim3 grid(B, K);
    int threads = std::min(256, ((D + 31) / 32) * 32);
    float inv_sqrt_c = 1.0f / sqrtf(curvature_abs);

    lorentz_pairwise_dist_fwd_kernel<<<grid, threads>>>(
        x.contiguous().data_ptr<float>(),
        y.contiguous().data_ptr<float>(),
        out_dist.data_ptr<float>(),
        out_inner.data_ptr<float>(),
        B, K, D, inv_sqrt_c, curvature_abs
    );
    return {out_dist, out_inner};
}

std::vector<torch::Tensor> lorentz_pairwise_dist_bwd(
    torch::Tensor grad_dist,
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor inner,
    float curvature_abs
) {
    int B = x.size(0);
    int K = y.size(1);
    int D = x.size(1);

    auto grad_x = torch::zeros_like(x);
    auto grad_y = torch::empty_like(y);

    dim3 grid(B, K);
    int threads = std::min(256, ((D + 31) / 32) * 32);
    float sqrt_c = sqrtf(curvature_abs);

    lorentz_pairwise_dist_bwd_kernel<<<grid, threads>>>(
        grad_dist.contiguous().data_ptr<float>(),
        x.contiguous().data_ptr<float>(),
        y.contiguous().data_ptr<float>(),
        inner.contiguous().data_ptr<float>(),
        grad_x.data_ptr<float>(),
        grad_y.data_ptr<float>(),
        B, K, D, sqrt_c, curvature_abs
    );
    return {grad_x, grad_y};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lorentz_pairwise_dist_fwd", &lorentz_pairwise_dist_fwd, "Fused Lorentzian Geodesic Distance Forward (CUDA)");
    m.def("lorentz_pairwise_dist_bwd", &lorentz_pairwise_dist_bwd, "Fused Lorentzian Geodesic Distance Backward (CUDA)");
}
