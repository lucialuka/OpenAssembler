#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

// Fused Invariant Point Attention (IPA) Forward Kernel with Online Softmax.
// Computes attention logits combining:
//   1. Scalar query-key dot product: (q_i . k_j) / sqrt(d)
//   2. Pairwise representation bias: b_{h, i, j}
//   3. SE(3)-invariant 3D point affinity: -0.5 * gamma_h * sum_p || T_i(q_pt) - T_j(k_pt) ||^2
// Without materializing the O(B * H * N * N * P * 3) pairwise 3D difference tensor.
__global__ void fused_ipa_fwd_kernel(
    const float* __restrict__ q_scalar,   // [B, H, N, D]
    const float* __restrict__ k_scalar,   // [B, H, N, D]
    const float* __restrict__ v_scalar,   // [B, H, N, D]
    const float* __restrict__ q_pts,      // [B, H, N, P, 3] global-frame points
    const float* __restrict__ k_pts,      // [B, H, N, P, 3] global-frame points
    const float* __restrict__ v_pts,      // [B, H, N, Pv, 3] global-frame points
    const float* __restrict__ pair_bias,  // [B, H, N, N]
    const float* __restrict__ head_gamma, // [H]
    const float* __restrict__ mask,       // [B, N]
    float* __restrict__ out_scalar,       // [B, H, N, D]
    float* __restrict__ out_pts,          // [B, H, N, Pv, 3]
    int B, int H, int N, int D, int P, int Pv
) {
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float mask_i = mask[b * N + i];
    if (mask_i < 0.5f) return;

    const float w_l = rsqrtf(3.0f);
    const float scale_scalar = w_l * rsqrtf(static_cast<float>(D));
    const float scale_pt = -0.5f * w_l * head_gamma[h] * rsqrtf(static_cast<float>(9 * P) / 2.0f);

    const int q_base = ((b * H + h) * N + i) * D;
    const int qp_base = ((b * H + h) * N + i) * P * 3;
    const int bias_row = ((b * H + h) * N + i) * N;

    // Pass 1: online numerically stable max & sum_exp over j in [0, N)
    float m_i = -1e20f;
    float l_i = 0.0f;

    // Register accumulators (bounded by max D <= 64, Pv <= 16 in IPA configs)
    float acc_scalar[64];
    float acc_pts[16 * 3];
    for (int d = 0; d < D; ++d) acc_scalar[d] = 0.0f;
    for (int p = 0; p < Pv * 3; ++p) acc_pts[p] = 0.0f;

    for (int j = 0; j < N; ++j) {
        if (mask[b * N + j] < 0.5f) continue;

        const int k_base = ((b * H + h) * N + j) * D;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            dot = fmaf(q_scalar[q_base + d], k_scalar[k_base + d], dot);
        }

        const int kp_base = ((b * H + h) * N + j) * P * 3;
        float dist_sq = 0.0f;
        for (int p = 0; p < P; ++p) {
            const float dx = q_pts[qp_base + p * 3 + 0] - k_pts[kp_base + p * 3 + 0];
            const float dy = q_pts[qp_base + p * 3 + 1] - k_pts[kp_base + p * 3 + 1];
            const float dz = q_pts[qp_base + p * 3 + 2] - k_pts[kp_base + p * 3 + 2];
            dist_sq = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, dist_sq)));
        }

        const float logit = dot * scale_scalar + w_l * pair_bias[bias_row + j] + scale_pt * dist_sq;
        const float m_new = fmaxf(m_i, logit);
        const float exp_prev = __expf(m_i - m_new);
        const float exp_curr = __expf(logit - m_new);

        for (int d = 0; d < D; ++d) {
            acc_scalar[d] = fmaf(acc_scalar[d], exp_prev, exp_curr * v_scalar[k_base + d]);
        }

        const int vp_base = ((b * H + h) * N + j) * Pv * 3;
        for (int p = 0; p < Pv * 3; ++p) {
            acc_pts[p] = fmaf(acc_pts[p], exp_prev, exp_curr * v_pts[vp_base + p]);
        }

        l_i = fmaf(l_i, exp_prev, exp_curr);
        m_i = m_new;
    }

    const float inv_l = 1.0f / fmaxf(l_i, 1e-8f);
    for (int d = 0; d < D; ++d) {
        out_scalar[q_base + d] = acc_scalar[d] * inv_l;
    }
    const int outp_base = ((b * H + h) * N + i) * Pv * 3;
    for (int p = 0; p < Pv * 3; ++p) {
        out_pts[outp_base + p] = acc_pts[p] * inv_l;
    }
}

}  // namespace

std::vector<torch::Tensor> fused_ipa_forward(
    torch::Tensor q_scalar,
    torch::Tensor k_scalar,
    torch::Tensor v_scalar,
    torch::Tensor q_pts,
    torch::Tensor k_pts,
    torch::Tensor v_pts,
    torch::Tensor pair_bias,
    torch::Tensor head_gamma,
    torch::Tensor mask
) {
    TORCH_CHECK(q_scalar.is_cuda(), "q_scalar must be CUDA");
    const int B = q_scalar.size(0);
    const int H = q_scalar.size(1);
    const int N = q_scalar.size(2);
    const int D = q_scalar.size(3);
    const int P = q_pts.size(3);
    const int Pv = v_pts.size(3);
    TORCH_CHECK(D <= 64 && Pv <= 16, "Kernel register budget supports D<=64, Pv<=16");

    auto out_scalar = torch::zeros_like(q_scalar);
    auto out_pts = torch::zeros_like(v_pts);

    const int threads = 64;
    dim3 grid(B * H, (N + threads - 1) / threads);
    fused_ipa_fwd_kernel<<<grid, threads>>>(
        q_scalar.data_ptr<float>(),
        k_scalar.data_ptr<float>(),
        v_scalar.data_ptr<float>(),
        q_pts.data_ptr<float>(),
        k_pts.data_ptr<float>(),
        v_pts.data_ptr<float>(),
        pair_bias.data_ptr<float>(),
        head_gamma.data_ptr<float>(),
        mask.data_ptr<float>(),
        out_scalar.data_ptr<float>(),
        out_pts.data_ptr<float>(),
        B, H, N, D, P, Pv
    );
    return {out_scalar, out_pts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fused_ipa_forward, "Fused Online-Softmax Invariant Point Attention (CUDA)");
}
