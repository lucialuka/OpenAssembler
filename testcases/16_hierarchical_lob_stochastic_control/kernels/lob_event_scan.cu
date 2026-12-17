#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

// Custom CUDA C++ exponential-decay Hawkes order-flow scan over irregular nanosecond/millisecond
// L3 Limit Order Book ticks.
// Recurrence per channel c:
//   h[b, t, c] = exp(-beta[c] * dt[b, t]) * h[b, t-1, c] + x[b, t, c]
// Runs one CUDA thread per (batch, channel) sequence with register-resident recurrence
// and exact reverse-time adjoint backward recurrence.
__global__ void lob_hawkes_scan_fwd_kernel(
    const float* __restrict__ x,      // [B, T, C]
    const float* __restrict__ dt,     // [B, T]
    const float* __restrict__ beta,   // [C] positive decay rates
    float* __restrict__ h_out,        // [B, T, C]
    int B,
    int T,
    int C
) {
    int bc = blockIdx.x * blockDim.x + threadIdx.x;
    if (bc >= B * C) return;

    int b = bc / C;
    int c = bc % C;
    float decay_rate = beta[c];
    float state = 0.0f;

    for (int t = 0; t < T; ++t) {
        float decay = __expf(-decay_rate * dt[b * T + t]);
        float val = x[(b * T + t) * C + c];
        state = decay * state + val;
        h_out[(b * T + t) * C + c] = state;
    }
}

__global__ void lob_hawkes_scan_bwd_kernel(
    const float* __restrict__ grad_h, // [B, T, C]
    const float* __restrict__ h_out,  // [B, T, C]
    const float* __restrict__ dt,     // [B, T]
    const float* __restrict__ beta,   // [C]
    float* __restrict__ grad_x,       // [B, T, C]
    float* __restrict__ grad_beta,    // [C]
    int B,
    int T,
    int C
) {
    int bc = blockIdx.x * blockDim.x + threadIdx.x;
    if (bc >= B * C) return;

    int b = bc / C;
    int c = bc % C;
    float decay_rate = beta[c];
    float adj = 0.0f;
    float local_gbeta = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        int idx = (b * T + t) * C + c;
        adj += grad_h[idx];
        grad_x[idx] = adj;

        if (t > 0) {
            float dt_val = dt[b * T + t];
            float decay = __expf(-decay_rate * dt_val);
            float h_prev = h_out[(b * T + (t - 1)) * C + c];
            local_gbeta += adj * (-dt_val * decay * h_prev);
            adj *= decay;
        }
    }
    atomicAdd(grad_beta + c, local_gbeta);
}

}  // namespace

torch::Tensor lob_hawkes_scan_fwd(torch::Tensor x, torch::Tensor dt, torch::Tensor beta) {
    int B = x.size(0);
    int T = x.size(1);
    int C = x.size(2);
    auto h_out = torch::empty_like(x);

    int threads = 256;
    int blocks = (B * C + threads - 1) / threads;
    lob_hawkes_scan_fwd_kernel<<<blocks, threads>>>(
        x.contiguous().data_ptr<float>(),
        dt.contiguous().data_ptr<float>(),
        beta.contiguous().data_ptr<float>(),
        h_out.data_ptr<float>(),
        B, T, C
    );
    return h_out;
}

std::vector<torch::Tensor> lob_hawkes_scan_bwd(
    torch::Tensor grad_h,
    torch::Tensor h_out,
    torch::Tensor dt,
    torch::Tensor beta
) {
    int B = h_out.size(0);
    int T = h_out.size(1);
    int C = h_out.size(2);
    auto grad_x = torch::empty_like(h_out);
    auto grad_beta = torch::zeros_like(beta);

    int threads = 256;
    int blocks = (B * C + threads - 1) / threads;
    lob_hawkes_scan_bwd_kernel<<<blocks, threads>>>(
        grad_h.contiguous().data_ptr<float>(),
        h_out.contiguous().data_ptr<float>(),
        dt.contiguous().data_ptr<float>(),
        beta.contiguous().data_ptr<float>(),
        grad_x.data_ptr<float>(),
        grad_beta.data_ptr<float>(),
        B, T, C
    );
    return {grad_x, grad_beta};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lob_hawkes_scan_fwd", &lob_hawkes_scan_fwd, "Irregular-Time LOB Hawkes Scan Forward (CUDA)");
    m.def("lob_hawkes_scan_bwd", &lob_hawkes_scan_bwd, "Irregular-Time LOB Hawkes Scan Backward (CUDA)");
}
