#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kWarpSize = 32;
constexpr int kChunkLen = 128;

// Associative operator for linear recurrence: (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)
struct ScanPair {
    float a;
    float b;
};

__device__ __forceinline__ ScanPair combine_scan(const ScanPair& prev, const ScanPair& curr) {
    return {curr.a * prev.a, fmaf(curr.a, prev.b, curr.b)};
}

__device__ __forceinline__ ScanPair warp_inclusive_scan(ScanPair val, int lane_id) {
    #pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        float prev_a = __shfl_up_sync(0xffffffff, val.a, offset);
        float prev_b = __shfl_up_sync(0xffffffff, val.b, offset);
        if (lane_id >= offset) {
            val = combine_scan({prev_a, prev_b}, val);
        }
    }
    return val;
}

// Forward kernel: chunked warp-parallel selective scan over sequence length L.
// Shapes:
//   u, delta: [B, D, L]
//   A:        [D, N] (negative log-decay parameters)
//   B_in, C:  [B, N, L]
//   D_skip:   [D]
//   out:      [B, D, L]
//   h_cache:  [B, D, N, L] (hidden states saved for exact analytical backward)
__global__ void selective_scan_fwd_kernel(
    const float* __restrict__ u,
    const float* __restrict__ delta,
    const float* __restrict__ A,
    const float* __restrict__ B_in,
    const float* __restrict__ C_in,
    const float* __restrict__ D_skip,
    float* __restrict__ out,
    float* __restrict__ h_cache,
    int batch_size,
    int dim,
    int state_dim,
    int seq_len
) {
    const int bd_idx = blockIdx.x;
    const int b = bd_idx / dim;
    const int d = bd_idx % dim;
    const int n = blockIdx.y;  // state channel index [0, N)
    const int tid = threadIdx.x;  // [0, kChunkLen)
    const int warp_id = tid / kWarpSize;
    const int lane_id = tid % kWarpSize;
    const int num_warps = kChunkLen / kWarpSize;

    __shared__ ScanPair warp_totals[4];
    __shared__ float running_state;
    if (tid == 0) {
        running_state = 0.0f;
    }
    __syncthreads();

    const float a_param = A[d * state_dim + n];
    const float d_val = D_skip[d];
    const int u_base = (b * dim + d) * seq_len;
    const int bc_base = (b * state_dim + n) * seq_len;
    const int h_base = ((b * dim + d) * state_dim + n) * seq_len;

    for (int chunk_start = 0; chunk_start < seq_len; chunk_start += kChunkLen) {
        const int t = chunk_start + tid;
        ScanPair elem{1.0f, 0.0f};
        float u_val = 0.0f;
        float c_val = 0.0f;

        if (t < seq_len) {
            u_val = u[u_base + t];
            const float dt = delta[u_base + t];
            const float b_val = B_in[bc_base + t];
            c_val = C_in[bc_base + t];
            elem.a = __expf(dt * a_param);
            elem.b = dt * b_val * u_val;
        }

        // Step 1: Intra-warp inclusive associative scan
        ScanPair scanned = warp_inclusive_scan(elem, lane_id);

        if (lane_id == kWarpSize - 1) {
            warp_totals[warp_id] = scanned;
        }
        __syncthreads();

        // Step 2: Warp 0 scans the warp-level totals
        if (warp_id == 0 && lane_id < num_warps) {
            ScanPair wt = warp_totals[lane_id];
            #pragma unroll
            for (int offset = 1; offset < 4; offset <<= 1) {
                float pa = __shfl_up_sync(0x0f, wt.a, offset);
                float pb = __shfl_up_sync(0x0f, wt.b, offset);
                if (lane_id >= offset) {
                    wt = combine_scan({pa, pb}, wt);
                }
            }
            warp_totals[lane_id] = wt;
        }
        __syncthreads();

        // Step 3: Prefix combine with prior warps + previous chunk carry state
        if (warp_id > 0) {
            scanned = combine_scan(warp_totals[warp_id - 1], scanned);
        }
        const float h_t = fmaf(scanned.a, running_state, scanned.b);

        if (t < seq_len) {
            h_cache[h_base + t] = h_t;
            float contrib = c_val * h_t;
            if (n == 0) {
                contrib += d_val * u_val;
            }
            atomicAdd(&out[u_base + t], contrib);
        }

        __syncthreads();
        if (tid == kChunkLen - 1) {
            running_state = h_t;
        }
        __syncthreads();
    }
}

// Backward kernel: reverse-time recurrence for analytical gradients wrt u, delta, A, B, C, D.
__global__ void selective_scan_bwd_kernel(
    const float* __restrict__ dout,
    const float* __restrict__ u,
    const float* __restrict__ delta,
    const float* __restrict__ A,
    const float* __restrict__ B_in,
    const float* __restrict__ C_in,
    const float* __restrict__ D_skip,
    const float* __restrict__ h_cache,
    float* __restrict__ du,
    float* __restrict__ ddelta,
    float* __restrict__ dA,
    float* __restrict__ dB,
    float* __restrict__ dC,
    float* __restrict__ dD,
    int batch_size,
    int dim,
    int state_dim,
    int seq_len
) {
    const int bd_idx = blockIdx.x;
    const int b = bd_idx / dim;
    const int d = bd_idx % dim;
    const int n = threadIdx.x;
    if (n >= state_dim) return;

    const float a_param = A[d * state_dim + n];
    const float d_val = D_skip[d];
    const int u_base = (b * dim + d) * seq_len;
    const int bc_base = (b * state_dim + n) * seq_len;
    const int h_base = ((b * dim + d) * state_dim + n) * seq_len;

    float dh_next = 0.0f;
    float grad_a_acc = 0.0f;
    float grad_d_acc = 0.0f;

    for (int t = seq_len - 1; t >= 0; --t) {
        const float dy = dout[u_base + t];
        const float u_t = u[u_base + t];
        const float dt = delta[u_base + t];
        const float b_t = B_in[bc_base + t];
        const float c_t = C_in[bc_base + t];
        const float h_t = h_cache[h_base + t];
        const float h_prev = (t > 0) ? h_cache[h_base + t - 1] : 0.0f;
        const float exp_da = __expf(dt * a_param);

        const float dh = dy * c_t + dh_next;
        const float d_c = dy * h_t;
        const float d_b = dh * dt * u_t;
        const float d_u_local = dh * dt * b_t + (n == 0 ? dy * d_val : 0.0f);
        const float d_dt_local = dh * (a_param * exp_da * h_prev + b_t * u_t);

        grad_a_acc += dh * dt * exp_da * h_prev;
        if (n == 0) {
            grad_d_acc += dy * u_t;
        }

        atomicAdd(&du[u_base + t], d_u_local);
        atomicAdd(&ddelta[u_base + t], d_dt_local);
        atomicAdd(&dB[bc_base + t], d_b);
        atomicAdd(&dC[bc_base + t], d_c);

        dh_next = dh * exp_da;
    }

    atomicAdd(&dA[d * state_dim + n], grad_a_acc);
    if (n == 0) {
        atomicAdd(&dD[d], grad_d_acc);
    }
}

}  // namespace

std::vector<torch::Tensor> selective_scan_forward(
    torch::Tensor u,
    torch::Tensor delta,
    torch::Tensor A,
    torch::Tensor B_in,
    torch::Tensor C_in,
    torch::Tensor D_skip
) {
    TORCH_CHECK(u.is_cuda(), "u must be a CUDA tensor");
    const int batch_size = u.size(0);
    const int dim = u.size(1);
    const int seq_len = u.size(2);
    const int state_dim = A.size(1);

    auto out = torch::zeros_like(u);
    auto h_cache = torch::empty({batch_size, dim, state_dim, seq_len}, u.options());

    dim3 grid(batch_size * dim, state_dim);
    dim3 block(kChunkLen);

    selective_scan_fwd_kernel<<<grid, block>>>(
        u.data_ptr<float>(),
        delta.data_ptr<float>(),
        A.data_ptr<float>(),
        B_in.data_ptr<float>(),
        C_in.data_ptr<float>(),
        D_skip.data_ptr<float>(),
        out.data_ptr<float>(),
        h_cache.data_ptr<float>(),
        batch_size,
        dim,
        state_dim,
        seq_len
    );
    return {out, h_cache};
}

std::vector<torch::Tensor> selective_scan_backward(
    torch::Tensor dout,
    torch::Tensor u,
    torch::Tensor delta,
    torch::Tensor A,
    torch::Tensor B_in,
    torch::Tensor C_in,
    torch::Tensor D_skip,
    torch::Tensor h_cache
) {
    const int batch_size = u.size(0);
    const int dim = u.size(1);
    const int seq_len = u.size(2);
    const int state_dim = A.size(1);

    auto du = torch::zeros_like(u);
    auto ddelta = torch::zeros_like(delta);
    auto dA = torch::zeros_like(A);
    auto dB = torch::zeros_like(B_in);
    auto dC = torch::zeros_like(C_in);
    auto dD = torch::zeros_like(D_skip);

    dim3 grid(batch_size * dim);
    dim3 block(state_dim);

    selective_scan_bwd_kernel<<<grid, block>>>(
        dout.data_ptr<float>(),
        u.data_ptr<float>(),
        delta.data_ptr<float>(),
        A.data_ptr<float>(),
        B_in.data_ptr<float>(),
        C_in.data_ptr<float>(),
        D_skip.data_ptr<float>(),
        h_cache.data_ptr<float>(),
        du.data_ptr<float>(),
        ddelta.data_ptr<float>(),
        dA.data_ptr<float>(),
        dB.data_ptr<float>(),
        dC.data_ptr<float>(),
        dD.data_ptr<float>(),
        batch_size,
        dim,
        state_dim,
        seq_len
    );
    return {du, ddelta, dA, dB, dC, dD};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &selective_scan_forward, "Fused Selective Scan Forward (CUDA)");
    m.def("backward", &selective_scan_backward, "Fused Selective Scan Backward (CUDA)");
}
