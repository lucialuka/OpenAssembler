#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int TILE_W = 16;
constexpr int TILE_H = 16;
constexpr int BATCH_G = 128;

// Forward tile-based 2D anisotropic Gaussian splatting rasterizer.
// means2d: [N, 2] pixel coordinates
// conic:   [N, 3] symmetric inverse 2D covariance (a, b, c)
// colors:  [N, 3] RGB view-dependent SH evaluated colors
// depths:  [N]    camera-space z depth (pre-sorted front-to-back)
// opacity: [N]    activated opacity in (0, 1)
// out_rgb: [H, W, 3], out_depth: [H, W], out_T: [H, W] final transmittance
__global__ void tile_gaussian_rasterize_fwd_kernel(
    const float* __restrict__ means2d,
    const float* __restrict__ conic,
    const float* __restrict__ colors,
    const float* __restrict__ depths,
    const float* __restrict__ opacity,
    float* __restrict__ out_rgb,
    float* __restrict__ out_depth,
    float* __restrict__ out_T,
    int N,
    int H,
    int W
) {
    int px = blockIdx.x * TILE_W + threadIdx.x;
    int py = blockIdx.y * TILE_H + threadIdx.y;
    int tid = threadIdx.y * TILE_W + threadIdx.x;
    bool inside = (px < W && py < H);

    __shared__ float s_mean[BATCH_G * 2];
    __shared__ float s_conic[BATCH_G * 3];
    __shared__ float s_color[BATCH_G * 3];
    __shared__ float s_depth[BATCH_G];
    __shared__ float s_opac[BATCH_G];

    float T = 1.0f;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float accum_d = 0.0f;
    bool done = !inside;

    for (int base = 0; base < N; base += BATCH_G) {
        int count = min(BATCH_G, N - base);
        if (tid < count) {
            int idx = base + tid;
            s_mean[tid * 2 + 0] = means2d[idx * 2 + 0];
            s_mean[tid * 2 + 1] = means2d[idx * 2 + 1];
            s_conic[tid * 3 + 0] = conic[idx * 3 + 0];
            s_conic[tid * 3 + 1] = conic[idx * 3 + 1];
            s_conic[tid * 3 + 2] = conic[idx * 3 + 2];
            s_color[tid * 3 + 0] = colors[idx * 3 + 0];
            s_color[tid * 3 + 1] = colors[idx * 3 + 1];
            s_color[tid * 3 + 2] = colors[idx * 3 + 2];
            s_depth[tid] = depths[idx];
            s_opac[tid] = opacity[idx];
        }
        __syncthreads();

        if (!done) {
            for (int j = 0; j < count; ++j) {
                float dx = (float)px - s_mean[j * 2 + 0];
                float dy = (float)py - s_mean[j * 2 + 1];
                float a = s_conic[j * 3 + 0];
                float b = s_conic[j * 3 + 1];
                float c = s_conic[j * 3 + 2];

                float power = -0.5f * (a * dx * dx + c * dy * dy) - b * dx * dy;
                if (power > 0.0f || power < -18.0f) continue;

                float alpha = fminf(0.99f, s_opac[j] * __expf(power));
                if (alpha < 1.0f / 255.0f) continue;

                float weight = alpha * T;
                accum_r += weight * s_color[j * 3 + 0];
                accum_g += weight * s_color[j * 3 + 1];
                accum_b += weight * s_color[j * 3 + 2];
                accum_d += weight * s_depth[j];
                T *= (1.0f - alpha);
                if (T < 1e-4f) {
                    done = true;
                    break;
                }
            }
        }
        __syncthreads();
    }

    if (inside) {
        int out_idx = py * W + px;
        out_rgb[out_idx * 3 + 0] = accum_r;
        out_rgb[out_idx * 3 + 1] = accum_g;
        out_rgb[out_idx * 3 + 2] = accum_b;
        out_depth[out_idx] = accum_d;
        out_T[out_idx] = T;
    }
}

// Analytical back-to-front transmittance recursion backward pass
__global__ void tile_gaussian_rasterize_bwd_kernel(
    const float* __restrict__ means2d,
    const float* __restrict__ conic,
    const float* __restrict__ colors,
    const float* __restrict__ depths,
    const float* __restrict__ opacity,
    const float* __restrict__ final_T,
    const float* __restrict__ grad_rgb,
    const float* __restrict__ grad_depth,
    float* __restrict__ grad_means2d,
    float* __restrict__ grad_conic,
    float* __restrict__ grad_colors,
    float* __restrict__ grad_opacity,
    int N,
    int H,
    int W
) {
    int px = blockIdx.x * TILE_W + threadIdx.x;
    int py = blockIdx.y * TILE_H + threadIdx.y;
    if (px >= W || py >= H) return;

    int pid = py * W + px;
    float dL_dr = grad_rgb[pid * 3 + 0];
    float dL_dg = grad_rgb[pid * 3 + 1];
    float dL_db = grad_rgb[pid * 3 + 2];
    float dL_dd = grad_depth[pid];

    float T = final_T[pid];
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f, accum_d = 0.0f;

    for (int i = N - 1; i >= 0; --i) {
        float dx = (float)px - means2d[i * 2 + 0];
        float dy = (float)py - means2d[i * 2 + 1];
        float a = conic[i * 3 + 0];
        float b = conic[i * 3 + 1];
        float c = conic[i * 3 + 2];
        float power = -0.5f * (a * dx * dx + c * dy * dy) - b * dx * dy;
        if (power > 0.0f || power < -18.0f) continue;

        float G = __expf(power);
        float alpha = fminf(0.99f, opacity[i] * G);
        if (alpha < 1.0f / 255.0f) continue;

        T = T / fmaxf(1.0f - alpha, 1e-5f);
        float weight = alpha * T;

        atomicAdd(grad_colors + i * 3 + 0, weight * dL_dr);
        atomicAdd(grad_colors + i * 3 + 1, weight * dL_dg);
        atomicAdd(grad_colors + i * 3 + 2, weight * dL_db);

        float cr = colors[i * 3 + 0];
        float cg = colors[i * 3 + 1];
        float cb = colors[i * 3 + 2];
        float cd = depths[i];

        float dL_dalpha =
            T * (dL_dr * (cr - accum_r) + dL_dg * (cg - accum_g) + dL_db * (cb - accum_b) + dL_dd * (cd - accum_d));
        float dL_dG = dL_dalpha * opacity[i];
        float dL_dpower = dL_dG * G;

        atomicAdd(grad_opacity + i, dL_dalpha * G);
        atomicAdd(grad_means2d + i * 2 + 0, dL_dpower * (a * dx + b * dy));
        atomicAdd(grad_means2d + i * 2 + 1, dL_dpower * (b * dx + c * dy));
        atomicAdd(grad_conic + i * 3 + 0, -0.5f * dL_dpower * dx * dx);
        atomicAdd(grad_conic + i * 3 + 1, -dL_dpower * dx * dy);
        atomicAdd(grad_conic + i * 3 + 2, -0.5f * dL_dpower * dy * dy);

        accum_r = alpha * cr + (1.0f - alpha) * accum_r;
        accum_g = alpha * cg + (1.0f - alpha) * accum_g;
        accum_b = alpha * cb + (1.0f - alpha) * accum_b;
        accum_d = alpha * cd + (1.0f - alpha) * accum_d;
    }
}

}  // namespace

std::vector<torch::Tensor> rasterize_gaussians_fwd(
    torch::Tensor means2d,
    torch::Tensor conic,
    torch::Tensor colors,
    torch::Tensor depths,
    torch::Tensor opacity,
    int H,
    int W
) {
    int N = means2d.size(0);
    auto opts = means2d.options();
    auto out_rgb = torch::zeros({H, W, 3}, opts);
    auto out_depth = torch::zeros({H, W}, opts);
    auto out_T = torch::ones({H, W}, opts);

    dim3 grid((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H);
    dim3 block(TILE_W, TILE_H);
    tile_gaussian_rasterize_fwd_kernel<<<grid, block>>>(
        means2d.contiguous().data_ptr<float>(),
        conic.contiguous().data_ptr<float>(),
        colors.contiguous().data_ptr<float>(),
        depths.contiguous().data_ptr<float>(),
        opacity.contiguous().data_ptr<float>(),
        out_rgb.data_ptr<float>(),
        out_depth.data_ptr<float>(),
        out_T.data_ptr<float>(),
        N, H, W
    );
    return {out_rgb, out_depth, out_T};
}

std::vector<torch::Tensor> rasterize_gaussians_bwd(
    torch::Tensor means2d,
    torch::Tensor conic,
    torch::Tensor colors,
    torch::Tensor depths,
    torch::Tensor opacity,
    torch::Tensor final_T,
    torch::Tensor grad_rgb,
    torch::Tensor grad_depth
) {
    int N = means2d.size(0);
    int H = grad_depth.size(0);
    int W = grad_depth.size(1);

    auto g_means = torch::zeros_like(means2d);
    auto g_conic = torch::zeros_like(conic);
    auto g_colors = torch::zeros_like(colors);
    auto g_opac = torch::zeros_like(opacity);

    dim3 grid((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H);
    dim3 block(TILE_W, TILE_H);
    tile_gaussian_rasterize_bwd_kernel<<<grid, block>>>(
        means2d.contiguous().data_ptr<float>(),
        conic.contiguous().data_ptr<float>(),
        colors.contiguous().data_ptr<float>(),
        depths.contiguous().data_ptr<float>(),
        opacity.contiguous().data_ptr<float>(),
        final_T.contiguous().data_ptr<float>(),
        grad_rgb.contiguous().data_ptr<float>(),
        grad_depth.contiguous().data_ptr<float>(),
        g_means.data_ptr<float>(),
        g_conic.data_ptr<float>(),
        g_colors.data_ptr<float>(),
        g_opac.data_ptr<float>(),
        N, H, W
    );
    return {g_means, g_conic, g_colors, g_opac};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_gaussians_fwd", &rasterize_gaussians_fwd, "Tile 3DGS Forward Rasterizer (CUDA)");
    m.def("rasterize_gaussians_bwd", &rasterize_gaussians_bwd, "Tile 3DGS Backward Rasterizer (CUDA)");
}
