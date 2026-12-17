#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

// Custom CUDA C++ Weighted-Average Half-Perimeter Wirelength (WA-HPWL) forward + gradient kernel
// over variable-degree CSR hypernets.
// For each hypernet e:
//   WA_x(e) = (sum x_i exp(x_i/gamma)) / (sum exp(x_i/gamma))
//           - (sum x_i exp(-x_i/gamma)) / (sum exp(-x_i/gamma))
// Computed with max-shift numerical stability and direct atomic scatter of d(WA)/d(x_i).
__global__ void wa_hpwl_fwd_bwd_kernel(
    const float* __restrict__ coords,      // [N, 2]
    const int* __restrict__ net_ptr,       // [M + 1]
    const int* __restrict__ net_pins,      // [E]
    const float* __restrict__ net_weights, // [M]
    float* __restrict__ net_wl_out,        // [M]
    float* __restrict__ grad_coords,       // [N, 2]
    int M,
    float inv_gamma
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= M) return;

    int start = net_ptr[e];
    int end = net_ptr[e + 1];
    if (end - start <= 1) {
        net_wl_out[e] = 0.0f;
        return;
    }

    float w_net = net_weights[e];
    float total_wl = 0.0f;

    #pragma unroll
    for (int axis = 0; axis < 2; ++axis) {
        float max_v = -FLT_MAX;
        float min_v = FLT_MAX;
        for (int p = start; p < end; ++p) {
            float v = coords[net_pins[p] * 2 + axis];
            max_v = fmaxf(max_v, v);
            min_v = fminf(min_v, v);
        }

        float sum_pos = 0.0f, sum_v_pos = 0.0f;
        float sum_neg = 0.0f, sum_v_neg = 0.0f;
        for (int p = start; p < end; ++p) {
            float v = coords[net_pins[p] * 2 + axis];
            float ep = __expf((v - max_v) * inv_gamma);
            float en = __expf((min_v - v) * inv_gamma);
            sum_pos += ep;
            sum_v_pos += v * ep;
            sum_neg += en;
            sum_v_neg += v * en;
        }

        float wa_max = sum_v_pos / fmaxf(sum_pos, 1e-8f);
        float wa_min = sum_v_neg / fmaxf(sum_neg, 1e-8f);
        total_wl += (wa_max - wa_min);

        // Analytical gradient d(wa_max - wa_min) / dv_i scattered directly to cell pins
        for (int p = start; p < end; ++p) {
            int cell = net_pins[p];
            float v = coords[cell * 2 + axis];
            float ep = __expf((v - max_v) * inv_gamma);
            float en = __expf((min_v - v) * inv_gamma);

            float d_pos = (ep / fmaxf(sum_pos, 1e-8f)) * (1.0f + inv_gamma * (v - wa_max));
            float d_neg = (en / fmaxf(sum_neg, 1e-8f)) * (1.0f - inv_gamma * (v - wa_min));
            float grad_v = w_net * (d_pos - d_neg);
            atomicAdd(grad_coords + cell * 2 + axis, grad_v);
        }
    }

    net_wl_out[e] = w_net * total_wl;
}

// 2D smooth bell-shaped cell area density splatting onto a G x G electrostatic die grid
__global__ void scatter_density_grid_kernel(
    const float* __restrict__ coords,      // [N, 2]
    const float* __restrict__ sizes,       // [N, 2]
    const long* __restrict__ batch_idx,    // [N]
    float* __restrict__ density_grid,      // [B, G, G]
    int N,
    int G
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int b = (int)batch_idx[i];
    float cx = coords[i * 2 + 0] * G;
    float cy = coords[i * 2 + 1] * G;
    float w = fmaxf(sizes[i * 2 + 0] * G, 1.0f);
    float h = fmaxf(sizes[i * 2 + 1] * G, 1.0f);

    int x0 = max(0, (int)floorf(cx - 0.5f * w));
    int x1 = min(G - 1, (int)ceilf(cx + 0.5f * w));
    int y0 = max(0, (int)floorf(cy - 0.5f * h));
    int y1 = min(G - 1, (int)ceilf(cy + 0.5f * h));

    float cell_area = sizes[i * 2 + 0] * sizes[i * 2 + 1] * G * G;
    float norm = fmaxf((float)((x1 - x0 + 1) * (y1 - y0 + 1)), 1.0f);
    float val = cell_area / norm;

    for (int gy = y0; gy <= y1; ++gy) {
        for (int gx = x0; gx <= x1; ++gx) {
            atomicAdd(density_grid + (b * G + gy) * G + gx, val);
        }
    }
}

}  // namespace

std::vector<torch::Tensor> wa_hpwl_fused(
    torch::Tensor coords,
    torch::Tensor net_ptr,
    torch::Tensor net_pins,
    torch::Tensor net_weights,
    float gamma
) {
    int M = net_weights.size(0);
    auto net_wl = torch::zeros({M}, coords.options());
    auto grad_coords = torch::zeros_like(coords);
    int threads = 256;
    int blocks = (M + threads - 1) / threads;

    wa_hpwl_fwd_bwd_kernel<<<blocks, threads>>>(
        coords.contiguous().data_ptr<float>(),
        net_ptr.contiguous().data_ptr<int>(),
        net_pins.contiguous().data_ptr<int>(),
        net_weights.contiguous().data_ptr<float>(),
        net_wl.data_ptr<float>(),
        grad_coords.data_ptr<float>(),
        M,
        1.0f / gamma
    );
    return {net_wl, grad_coords};
}

torch::Tensor scatter_density_grid(
    torch::Tensor coords,
    torch::Tensor sizes,
    torch::Tensor batch_idx,
    int B,
    int G
) {
    int N = coords.size(0);
    auto grid = torch::zeros({B, G, G}, coords.options());
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    scatter_density_grid_kernel<<<blocks, threads>>>(
        coords.contiguous().data_ptr<float>(),
        sizes.contiguous().data_ptr<float>(),
        batch_idx.contiguous().data_ptr<long>(),
        grid.data_ptr<float>(),
        N, G
    );
    return grid;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("wa_hpwl_fused", &wa_hpwl_fused, "Fused CSR Weighted-Average HPWL Forward & Grad (CUDA)");
    m.def("scatter_density_grid", &scatter_density_grid, "2D Electrostatic Bin Density Scatter (CUDA)");
}
