#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr float EIG_FLOOR = 1e-5f;

// Batched symmetric cyclic Jacobi eigendecomposition + matrix logarithm for small-to-medium
// SPD covariance matrices (N <= 64) used in Riemannian BCI decoding.
// Each block processes one SPD matrix A_b [N, N] in shared memory.
__global__ void batched_spd_logm_fwd_kernel(
    const float* __restrict__ A_in,
    float* __restrict__ logA_out,
    float* __restrict__ V_out,
    float* __restrict__ evals_out,
    int B,
    int N,
    int max_sweeps
) {
    int b = blockIdx.x;
    if (b >= B) return;

    extern __shared__ float smem[];
    float* A = smem;               // [N * N]
    float* V = smem + N * N;       // [N * N]

    int tid = threadIdx.x;
    int total = N * N;

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int r = idx / N;
        int c = idx % N;
        A[idx] = 0.5f * (A_in[b * total + r * N + c] + A_in[b * total + c * N + r]);
        V[idx] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Cyclic Jacobi rotations executed on thread 0 for deterministic Givens orthogonality,
    // followed by parallel row/column rotation updates across threads.
    __shared__ float s_cos, s_sin;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        for (int p = 0; p < N - 1; ++p) {
            for (int q = p + 1; q < N; ++q) {
                if (tid == 0) {
                    float apq = A[p * N + q];
                    if (fabsf(apq) > 1e-7f) {
                        float app = A[p * N + p];
                        float aqq = A[q * N + q];
                        float tau = (aqq - app) / (2.0f * apq);
                        float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                                                : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
                        s_cos = rsqrtf(1.0f + t * t);
                        s_sin = t * s_cos;
                    } else {
                        s_cos = 1.0f;
                        s_sin = 0.0f;
                    }
                }
                __syncthreads();

                float c = s_cos;
                float s = s_sin;
                if (s != 0.0f) {
                    // Parallel similarity update A <- G^T A G and V <- V G
                    for (int k = tid; k < N; k += blockDim.x) {
                        if (k != p && k != q) {
                            float akp = A[k * N + p];
                            float akq = A[k * N + q];
                            float np = c * akp - s * akq;
                            float nq = s * akp + c * akq;
                            A[k * N + p] = np;
                            A[p * N + k] = np;
                            A[k * N + q] = nq;
                            A[q * N + k] = nq;
                        }
                        float vkp = V[k * N + p];
                        float vkq = V[k * N + q];
                        V[k * N + p] = c * vkp - s * vkq;
                        V[k * N + q] = s * vkp + c * vkq;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        float app = A[p * N + p];
                        float aqq = A[q * N + q];
                        float apq = A[p * N + q];
                        A[p * N + p] = c * c * app - 2.0f * s * c * apq + s * s * aqq;
                        A[q * N + q] = s * s * app + 2.0f * s * c * apq + c * c * aqq;
                        A[p * N + q] = 0.0f;
                        A[q * N + p] = 0.0f;
                    }
                    __syncthreads();
                }
            }
        }
    }

    // Store clamped eigenvalues and eigenvectors, then reconstruct log(A) = V diag(log lambda) V^T
    for (int i = tid; i < N; i += blockDim.x) {
        evals_out[b * N + i] = fmaxf(A[i * N + i], EIG_FLOOR);
    }
    for (int idx = tid; idx < total; idx += blockDim.x) {
        V_out[b * total + idx] = V[idx];
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int r = idx / N;
        int c = idx % N;
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) {
            float log_lam = logf(fmaxf(A[k * N + k], EIG_FLOOR));
            acc += V[r * N + k] * log_lam * V[c * N + k];
        }
        logA_out[b * total + idx] = acc;
    }
}

// Daleckii-Krein analytical Fréchet derivative backward pass for matrix logarithm:
// dL/dA = V (K_log odot (V^T sym(dL/dlogA) V)) V^T
// where K_log[i, j] = (log(l_i) - log(l_j)) / (l_i - l_j) if i != j else 1 / l_i
__global__ void batched_spd_logm_bwd_kernel(
    const float* __restrict__ grad_logA,
    const float* __restrict__ V,
    const float* __restrict__ evals,
    float* __restrict__ grad_A,
    int B,
    int N
) {
    int b = blockIdx.x;
    if (b >= B) return;

    extern __shared__ float smem[];
    float* M = smem;            // [N * N] V^T sym(G) V
    float* S = smem + N * N;    // [N * N] K_log odot M

    int tid = threadIdx.x;
    int total = N * N;
    const float* Vb = V + b * total;
    const float* Gb = grad_logA + b * total;
    const float* lb = evals + b * N;

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int i = idx / N;
        int j = idx % N;
        float acc = 0.0f;
        for (int p = 0; p < N; ++p) {
            float vp = Vb[p * N + i];
            for (int q = 0; q < N; ++q) {
                float sym_g = 0.5f * (Gb[p * N + q] + Gb[q * N + p]);
                acc += vp * sym_g * Vb[q * N + j];
            }
        }
        M[idx] = acc;
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int i = idx / N;
        int j = idx % N;
        float li = lb[i];
        float lj = lb[j];
        float k_ij = (fabsf(li - lj) < 1e-5f) ? (1.0f / li) : ((logf(li) - logf(lj)) / (li - lj));
        S[idx] = M[idx] * k_ij;
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int r = idx / N;
        int c = idx % N;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            float vr = Vb[r * N + i];
            for (int j = 0; j < N; ++j) {
                acc += vr * S[i * N + j] * Vb[c * N + j];
            }
        }
        grad_A[b * total + idx] = acc;
    }
}

}  // namespace

std::vector<torch::Tensor> batched_spd_logm_fwd(torch::Tensor A, int max_sweeps) {
    int B = A.size(0);
    int N = A.size(1);
    auto logA = torch::empty_like(A);
    auto V = torch::empty_like(A);
    auto evals = torch::empty({B, N}, A.options());

    size_t smem_bytes = 2 * N * N * sizeof(float);
    batched_spd_logm_fwd_kernel<<<B, std::min(128, N * 2), smem_bytes>>>(
        A.contiguous().data_ptr<float>(),
        logA.data_ptr<float>(),
        V.data_ptr<float>(),
        evals.data_ptr<float>(),
        B, N, max_sweeps
    );
    return {logA, V, evals};
}

torch::Tensor batched_spd_logm_bwd(torch::Tensor grad_logA, torch::Tensor V, torch::Tensor evals) {
    int B = V.size(0);
    int N = V.size(1);
    auto grad_A = torch::empty_like(V);
    size_t smem_bytes = 2 * N * N * sizeof(float);
    batched_spd_logm_bwd_kernel<<<B, std::min(128, N * 2), smem_bytes>>>(
        grad_logA.contiguous().data_ptr<float>(),
        V.contiguous().data_ptr<float>(),
        evals.contiguous().data_ptr<float>(),
        grad_A.data_ptr<float>(),
        B, N
    );
    return grad_A;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batched_spd_logm_fwd", &batched_spd_logm_fwd, "Batched SPD Matrix Log Forward (CUDA)");
    m.def("batched_spd_logm_bwd", &batched_spd_logm_bwd, "Batched SPD Matrix Log Daleckii-Krein Backward (CUDA)");
}
