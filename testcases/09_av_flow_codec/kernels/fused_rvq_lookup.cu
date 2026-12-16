#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cfloat>

namespace {

constexpr int kWarpSize = 32;

// Warp-level argmin reduction returning both minimum L2 distance and winning codebook index.
__device__ __forceinline__ void warp_argmin(float& val, int& idx) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (other_val < val) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// Fused L2 Codebook Nearest-Neighbor Quantization Kernel.
// Each block processes one input latent token z_n [D], scanning all K codebook vectors [K, D]
// using shared memory caching for z_n, warp-level argmin reduction, and atomic usage histogramming.
__global__ void fused_rvq_lookup_kernel(
    const float* __restrict__ z,          // [N, D]
    const float* __restrict__ codebook,   // [K, D]
    float* __restrict__ quantized,        // [N, D]
    int64_t* __restrict__ indices,        // [N]
    int32_t* __restrict__ usage_counts,   // [K]
    int N,
    int K,
    int D
) {
    extern __shared__ float smem[];
    float* z_shared = smem;  // [D]

    const int token_idx = blockIdx.x;
    if (token_idx >= N) return;

    // Cooperatively load token vector z[token_idx] into shared memory
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        z_shared[d] = z[token_idx * D + d];
    }
    __syncthreads();

    float best_dist = FLT_MAX;
    int best_k = 0;

    // Each thread evaluates a strided subset of codebook entries
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float* cb_row = codebook + k * D;
        float dist = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float diff = z_shared[d] - cb_row[d];
            dist = fmaf(diff, diff, dist);
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_k = k;
        }
    }

    // Intra-warp argmin reduction
    warp_argmin(best_dist, best_k);

    __shared__ float warp_min_dist[8];
    __shared__ int warp_min_idx[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_min_dist[warp_id] = best_dist;
        warp_min_idx[warp_id] = best_k;
    }
    __syncthreads();

    __shared__ int winner_k;
    if (warp_id == 0) {
        const int n_warps = (blockDim.x + 31) >> 5;
        float d_val = (lane < n_warps) ? warp_min_dist[lane] : FLT_MAX;
        int k_val = (lane < n_warps) ? warp_min_idx[lane] : 0;
        warp_argmin(d_val, k_val);
        if (lane == 0) {
            winner_k = k_val;
            indices[token_idx] = static_cast<int64_t>(k_val);
            atomicAdd(&usage_counts[k_val], 1);
        }
    }
    __syncthreads();

    // Cooperatively write quantized vector codebook[winner_k] -> quantized[token_idx]
    const int chosen = winner_k;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        quantized[token_idx * D + d] = codebook[chosen * D + d];
    }
}

// Scatter-add gradient wrt codebook embeddings from upstream quantized gradients.
__global__ void fused_rvq_codebook_bwd_kernel(
    const float* __restrict__ grad_q,    // [N, D]
    const int64_t* __restrict__ indices, // [N]
    float* __restrict__ grad_codebook,   // [K, D]
    int N,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = idx / D;
    const int d = idx % D;
    if (token >= N) return;

    const int64_t k = indices[token];
    atomicAdd(&grad_codebook[k * D + d], grad_q[idx]);
}

}  // namespace

std::vector<torch::Tensor> rvq_lookup_forward(torch::Tensor z, torch::Tensor codebook) {
    TORCH_CHECK(z.is_cuda() && codebook.is_cuda(), "z and codebook must be CUDA tensors");
    const int N = z.size(0);
    const int D = z.size(1);
    const int K = codebook.size(0);

    auto quantized = torch::empty_like(z);
    auto indices = torch::empty({N}, z.options().dtype(torch::kInt64));
    auto usage_counts = torch::zeros({K}, z.options().dtype(torch::kInt32));

    const int threads = 256;
    const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
    fused_rvq_lookup_kernel<<<N, threads, smem_bytes>>>(
        z.data_ptr<float>(),
        codebook.data_ptr<float>(),
        quantized.data_ptr<float>(),
        indices.data_ptr<int64_t>(),
        usage_counts.data_ptr<int32_t>(),
        N, K, D
    );
    return {quantized, indices, usage_counts};
}

torch::Tensor rvq_codebook_backward(torch::Tensor grad_q, torch::Tensor indices, int K) {
    const int N = grad_q.size(0);
    const int D = grad_q.size(1);
    auto grad_cb = torch::zeros({K, D}, grad_q.options());
    const int total = N * D;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    fused_rvq_codebook_bwd_kernel<<<blocks, threads>>>(
        grad_q.data_ptr<float>(),
        indices.data_ptr<int64_t>(),
        grad_cb.data_ptr<float>(),
        N, D
    );
    return grad_cb;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rvq_lookup_forward, "Fused RVQ L2 Codebook Lookup (CUDA)");
    m.def("codebook_backward", &rvq_codebook_backward, "Fused RVQ Codebook Backward (CUDA)");
}
