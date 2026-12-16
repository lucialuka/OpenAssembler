#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

// Interval-sorted Frustum-to-BEV Pooling (Lift-Splat-Shoot v2) Forward Kernel.
// Each thread handles a single (interval_idx, channel_idx) pair, accumulating all
// depth-weighted multi-camera frustum voxels mapped to the same BEV grid cell without atomics.
__global__ void bev_pool_v2_fwd_kernel(
    const int c,
    const int n_intervals,
    const float* __restrict__ depth,      // [B, N_cam, D, H, W] flattened
    const float* __restrict__ feat,       // [B, N_cam, H, W, C] flattened
    const int* __restrict__ ranks_depth,  // [M] index into depth
    const int* __restrict__ ranks_feat,   // [M] index into feat (pixel-level)
    const int* __restrict__ ranks_bev,    // [M] target BEV cell index
    const int* __restrict__ interval_starts,
    const int* __restrict__ interval_lengths,
    float* __restrict__ out               // [B * BevH * BevW, C]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int interval_idx = idx / c;
    const int channel_idx = idx % c;
    if (interval_idx >= n_intervals) return;

    const int start = interval_starts[interval_idx];
    const int length = interval_lengths[interval_idx];
    const int bev_cell = ranks_bev[start];

    float psum = 0.0f;
    for (int i = 0; i < length; ++i) {
        const int ptr = start + i;
        const float d_prob = depth[ranks_depth[ptr]];
        const float f_val = feat[ranks_feat[ptr] * c + channel_idx];
        psum = fmaf(d_prob, f_val, psum);
    }

    out[bev_cell * c + channel_idx] = psum;
}

// Analytical backward kernel:
//   1. Accumulates d_feat via atomicAdd across depth hypotheses per pixel
//   2. Computes warp-reduced dot(d_out, feat) for d_depth per frustum point
__global__ void bev_pool_v2_bwd_kernel(
    const int c,
    const int n_points,
    const float* __restrict__ out_grad,   // [B * BevH * BevW, C]
    const float* __restrict__ depth,
    const float* __restrict__ feat,
    const int* __restrict__ ranks_depth,
    const int* __restrict__ ranks_feat,
    const int* __restrict__ ranks_bev,
    float* __restrict__ depth_grad,
    float* __restrict__ feat_grad
) {
    const int pt_idx = blockIdx.x;
    if (pt_idx >= n_points) return;

    const int d_idx = ranks_depth[pt_idx];
    const int f_idx = ranks_feat[pt_idx];
    const int b_idx = ranks_bev[pt_idx];
    const float d_val = depth[d_idx];

    float local_dot = 0.0f;
    for (int ch = threadIdx.x; ch < c; ch += blockDim.x) {
        const float g_out = out_grad[b_idx * c + ch];
        const float f_val = feat[f_idx * c + ch];
        local_dot = fmaf(g_out, f_val, local_dot);
        atomicAdd(&feat_grad[f_idx * c + ch], g_out * d_val);
    }

    // Warp reduction for scalar depth gradient
    unsigned mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_dot += __shfl_down_sync(mask, local_dot, offset);
    }

    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = local_dot;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int n_warps = (blockDim.x + 31) >> 5;
        float total = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xff, total, offset);
        }
        if (lane == 0) {
            atomicAdd(&depth_grad[d_idx], total);
        }
    }
}

}  // namespace

torch::Tensor bev_pool_v2_forward(
    torch::Tensor depth,
    torch::Tensor feat,
    torch::Tensor ranks_depth,
    torch::Tensor ranks_feat,
    torch::Tensor ranks_bev,
    torch::Tensor interval_starts,
    torch::Tensor interval_lengths,
    int out_bev_cells
) {
    TORCH_CHECK(depth.is_cuda() && feat.is_cuda(), "depth and feat must be CUDA tensors");
    const int c = feat.size(-1);
    const int n_intervals = interval_starts.size(0);
    auto out = torch::zeros({out_bev_cells, c}, feat.options());

    const int total_threads = n_intervals * c;
    const int threads = 256;
    const int blocks = (total_threads + threads - 1) / threads;

    if (n_intervals > 0) {
        bev_pool_v2_fwd_kernel<<<blocks, threads>>>(
            c,
            n_intervals,
            depth.data_ptr<float>(),
            feat.data_ptr<float>(),
            ranks_depth.data_ptr<int>(),
            ranks_feat.data_ptr<int>(),
            ranks_bev.data_ptr<int>(),
            interval_starts.data_ptr<int>(),
            interval_lengths.data_ptr<int>(),
            out.data_ptr<float>()
        );
    }
    return out;
}

std::vector<torch::Tensor> bev_pool_v2_backward(
    torch::Tensor out_grad,
    torch::Tensor depth,
    torch::Tensor feat,
    torch::Tensor ranks_depth,
    torch::Tensor ranks_feat,
    torch::Tensor ranks_bev
) {
    const int c = feat.size(-1);
    const int n_points = ranks_depth.size(0);
    auto depth_grad = torch::zeros_like(depth);
    auto feat_grad = torch::zeros_like(feat);

    const int threads = min(256, ((c + 31) / 32) * 32);
    if (n_points > 0) {
        bev_pool_v2_bwd_kernel<<<n_points, threads>>>(
            c,
            n_points,
            out_grad.data_ptr<float>(),
            depth.data_ptr<float>(),
            feat.data_ptr<float>(),
            ranks_depth.data_ptr<int>(),
            ranks_feat.data_ptr<int>(),
            ranks_bev.data_ptr<int>(),
            depth_grad.data_ptr<float>(),
            feat_grad.data_ptr<float>()
        );
    }
    return {depth_grad, feat_grad};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &bev_pool_v2_forward, "BEVPool v2 Forward (CUDA)");
    m.def("backward", &bev_pool_v2_backward, "BEVPool v2 Backward (CUDA)");
}
