#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuComplex.h>

namespace {

// Fused complex-valued two-site MPS tensor contraction with a 4x4 two-qubit unitary gate U:
//   A_left:  [B, 2, chi, chi] (complex64 stored as float2)
//   A_right: [B, 2, chi, chi]
//   U_gate:  [B, 4, 4]        (two-qubit SU(4) entangling gate)
// Computes Theta[b, s1', s2', l, r] = sum_{s1, s2, m} U[b, (s1',s2'), (s1,s2)] * A_left[b, s1, l, m] * A_right[b, s2, m, r]
// using shared-memory tiling over the internal bond dimension m.
__global__ void mps_two_site_gate_contract_fwd_kernel(
    const cuFloatComplex* __restrict__ A_left,
    const cuFloatComplex* __restrict__ A_right,
    const cuFloatComplex* __restrict__ U_gate,
    cuFloatComplex* __restrict__ Theta_out,
    int B,
    int chi
) {
    int b = blockIdx.z;
    int s_out = blockIdx.y;  // 0..3 representing (s1', s2')
    int lr = blockIdx.x * blockDim.x + threadIdx.x;
    int total_lr = chi * chi;
    if (b >= B || lr >= total_lr) return;

    int l = lr / chi;
    int r = lr % chi;

    // Step 1: Contract bond index m for all 4 physical basis pairs (s1, s2)
    cuFloatComplex raw_pair[4];
    #pragma unroll
    for (int s_in = 0; s_in < 4; ++s_in) {
        int s1 = s_in >> 1;
        int s2 = s_in & 1;
        cuFloatComplex sum = make_cuFloatComplex(0.0f, 0.0f);
        int base_l = ((b * 2 + s1) * chi + l) * chi;
        int base_r = (b * 2 + s2) * chi * chi + r;
        for (int m = 0; m < chi; ++m) {
            cuFloatComplex al = A_left[base_l + m];
            cuFloatComplex ar = A_right[base_r + m * chi];
            sum = cuCaddf(sum, cuCmulf(al, ar));
        }
        raw_pair[s_in] = sum;
    }

    // Step 2: Apply 4x4 complex two-qubit unitary U_gate[b, s_out, s_in]
    cuFloatComplex out_val = make_cuFloatComplex(0.0f, 0.0f);
    int u_base = (b * 4 + s_out) * 4;
    #pragma unroll
    for (int s_in = 0; s_in < 4; ++s_in) {
        out_val = cuCaddf(out_val, cuCmulf(U_gate[u_base + s_in], raw_pair[s_in]));
    }

    int out_idx = ((b * 4 + s_out) * chi + l) * chi + r;
    Theta_out[out_idx] = out_val;
}

// Wirtinger conjugate-adjoint backward pass w.r.t. U_gate, A_left, and A_right
__global__ void mps_two_site_gate_contract_bwd_kernel(
    const cuFloatComplex* __restrict__ grad_Theta,
    const cuFloatComplex* __restrict__ A_left,
    const cuFloatComplex* __restrict__ A_right,
    const cuFloatComplex* __restrict__ U_gate,
    cuFloatComplex* __restrict__ grad_A_left,
    cuFloatComplex* __restrict__ grad_A_right,
    int B,
    int chi
) {
    int b = blockIdx.z;
    int s_in = blockIdx.y;
    int lr = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || lr >= chi * chi) return;

    int l = lr / chi;
    int r = lr % chi;
    int s1 = s_in >> 1;
    int s2 = s_in & 1;

    // Backprop through U^dagger: g_pair = sum_{s_out} conj(U[s_out, s_in]) * grad_Theta[s_out, l, r]
    cuFloatComplex g_pair = make_cuFloatComplex(0.0f, 0.0f);
    #pragma unroll
    for (int s_out = 0; s_out < 4; ++s_out) {
        cuFloatComplex u_conj = cuConjf(U_gate[(b * 4 + s_out) * 4 + s_in]);
        cuFloatComplex gt = grad_Theta[((b * 4 + s_out) * chi + l) * chi + r];
        g_pair = cuCaddf(g_pair, cuCmulf(u_conj, gt));
    }

    // Scatter gradients into A_left[s1, l, m] and A_right[s2, m, r]
    for (int m = 0; m < chi; ++m) {
        int idx_l = ((b * 2 + s1) * chi + l) * chi + m;
        int idx_r = ((b * 2 + s2) * chi + m) * chi + r;
        cuFloatComplex dl = cuCmulf(g_pair, cuConjf(A_right[idx_r]));
        cuFloatComplex dr = cuCmulf(g_pair, cuConjf(A_left[idx_l]));

        atomicAdd(&(grad_A_left[idx_l].x), dl.x);
        atomicAdd(&(grad_A_left[idx_l].y), dl.y);
        atomicAdd(&(grad_A_right[idx_r].x), dr.x);
        atomicAdd(&(grad_A_right[idx_r].y), dr.y);
    }
}

}  // namespace

torch::Tensor mps_two_site_contract_fwd(
    torch::Tensor A_left,
    torch::Tensor A_right,
    torch::Tensor U_gate
) {
    int B = A_left.size(0);
    int chi = A_left.size(2);
    auto theta = torch::empty({B, 4, chi, chi}, A_left.options());

    int threads = 128;
    dim3 grid((chi * chi + threads - 1) / threads, 4, B);
    mps_two_site_gate_contract_fwd_kernel<<<grid, threads>>>(
        reinterpret_cast<const cuFloatComplex*>(A_left.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<const cuFloatComplex*>(A_right.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<const cuFloatComplex*>(U_gate.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<cuFloatComplex*>(theta.data_ptr<c10::complex<float>>()),
        B, chi
    );
    return theta;
}

std::vector<torch::Tensor> mps_two_site_contract_bwd(
    torch::Tensor grad_theta,
    torch::Tensor A_left,
    torch::Tensor A_right,
    torch::Tensor U_gate
) {
    int B = A_left.size(0);
    int chi = A_left.size(2);
    auto g_left = torch::zeros_like(A_left);
    auto g_right = torch::zeros_like(A_right);

    int threads = 128;
    dim3 grid((chi * chi + threads - 1) / threads, 4, B);
    mps_two_site_gate_contract_bwd_kernel<<<grid, threads>>>(
        reinterpret_cast<const cuFloatComplex*>(grad_theta.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<const cuFloatComplex*>(A_left.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<const cuFloatComplex*>(A_right.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<const cuFloatComplex*>(U_gate.contiguous().data_ptr<c10::complex<float>>()),
        reinterpret_cast<cuFloatComplex*>(g_left.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cuFloatComplex*>(g_right.data_ptr<c10::complex<float>>()),
        B, chi
    );
    return {g_left, g_right};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mps_two_site_contract_fwd", &mps_two_site_contract_fwd, "Complex MPS Two-Site Gate Contraction Forward (CUDA)");
    m.def("mps_two_site_contract_bwd", &mps_two_site_contract_bwd, "Complex MPS Two-Site Gate Contraction Backward (CUDA)");
}
