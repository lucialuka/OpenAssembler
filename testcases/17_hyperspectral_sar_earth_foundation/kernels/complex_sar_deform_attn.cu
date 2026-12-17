#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

// Wirtinger-differentiable Complex-Valued 2D Deformable Attention forward kernel for SAR feature maps.
// Preserves interferometric phase coherence by bilinearly sampling real & imaginary channels
// with complex-valued attention weights (w_re + i * w_im) at learned continuous offsets (dx, dy).
//
// feat_re, feat_im: [B, C, H, W]
// offsets:          [B, P, 2, H, W]  (delta_x, delta_y in pixel units)
// attn_re, attn_im: [B, P, H, W]     complex attention weights
// out_re, out_im:   [B, C, H, W]
__device__ __forceinline__ void bilinear_sample_complex(
    const float* __restrict__ re_img,
    const float* __restrict__ im_img,
    float x,
    float y,
    int H,
    int W,
    float& out_r,
    float& out_i
) {
    if (x <= -1.0f || x >= (float)W || y <= -1.0f || y >= (float)H) {
        out_r = 0.0f;
        out_i = 0.0f;
        return;
    }
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    float lx = x - (float)x0;
    float ly = y - (float)y0;
    float hx = 1.0f - lx;
    float hy = 1.0f - ly;

    float r = 0.0f, im = 0.0f;
    if (y0 >= 0 && y0 < H && x0 >= 0 && x0 < W) {
        float w = hx * hy;
        int idx = y0 * W + x0;
        r += w * re_img[idx];
        im += w * im_img[idx];
    }
    if (y0 >= 0 && y0 < H && x1 >= 0 && x1 < W) {
        float w = lx * hy;
        int idx = y0 * W + x1;
        r += w * re_img[idx];
        im += w * im_img[idx];
    }
    if (y1 >= 0 && y1 < H && x0 >= 0 && x0 < W) {
        float w = hx * ly;
        int idx = y1 * W + x0;
        r += w * re_img[idx];
        im += w * im_img[idx];
    }
    if (y1 >= 0 && y1 < H && x1 >= 0 && x1 < W) {
        float w = lx * ly;
        int idx = y1 * W + x1;
        r += w * re_img[idx];
        im += w * im_img[idx];
    }
    out_r = r;
    out_i = im;
}

__global__ void complex_deform_attn_fwd_kernel(
    const float* __restrict__ feat_re,
    const float* __restrict__ feat_im,
    const float* __restrict__ offsets,
    const float* __restrict__ attn_re,
    const float* __restrict__ attn_im,
    float* __restrict__ out_re,
    float* __restrict__ out_im,
    int B,
    int C,
    int H,
    int W,
    int P
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * H * W;
    if (idx >= total) return;

    int w = idx % W;
    int tmp = idx / W;
    int h = tmp % H;
    tmp /= H;
    int c = tmp % C;
    int b = tmp / C;

    const float* f_re = feat_re + (b * C + c) * H * W;
    const float* f_im = feat_im + (b * C + c) * H * W;

    float acc_re = 0.0f;
    float acc_im = 0.0f;

    for (int p = 0; p < P; ++p) {
        int off_base = ((b * P + p) * 2) * H * W + h * W + w;
        float dx = offsets[off_base];
        float dy = offsets[off_base + H * W];

        float samp_r, samp_i;
        bilinear_sample_complex(f_re, f_im, (float)w + dx, (float)h + dy, H, W, samp_r, samp_i);

        int a_idx = (b * P + p) * H * W + h * W + w;
        float wr = attn_re[a_idx];
        float wi = attn_im[a_idx];

        // Complex multiplication (wr + i*wi) * (samp_r + i*samp_i)
        acc_re += wr * samp_r - wi * samp_i;
        acc_im += wr * samp_i + wi * samp_r;
    }

    out_re[idx] = acc_re;
    out_im[idx] = acc_im;
}

// Wirtinger conjugate backward pass for complex deformable attention w.r.t. feat_re, feat_im
__global__ void complex_deform_attn_bwd_kernel(
    const float* __restrict__ grad_out_re,
    const float* __restrict__ grad_out_im,
    const float* __restrict__ offsets,
    const float* __restrict__ attn_re,
    const float* __restrict__ attn_im,
    float* __restrict__ grad_feat_re,
    float* __restrict__ grad_feat_im,
    int B,
    int C,
    int H,
    int W,
    int P
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * H * W;
    if (idx >= total) return;

    int w = idx % W;
    int tmp = idx / W;
    int h = tmp % H;
    tmp /= H;
    int c = tmp % C;
    int b = tmp / C;

    float go_r = grad_out_re[idx];
    float go_i = grad_out_im[idx];
    float* gf_re = grad_feat_re + (b * C + c) * H * W;
    float* gf_im = grad_feat_im + (b * C + c) * H * W;

    for (int p = 0; p < P; ++p) {
        int off_base = ((b * P + p) * 2) * H * W + h * W + w;
        float sx = (float)w + offsets[off_base];
        float sy = (float)h + offsets[off_base + H * W];

        int a_idx = (b * P + p) * H * W + h * W + w;
        float wr = attn_re[a_idx];
        float wi = attn_im[a_idx];

        // Wirtinger adjoint: conj(w) * grad_out
        float gs_r = wr * go_r + wi * go_i;
        float gs_i = wr * go_i - wi * go_r;

        int x0 = (int)floorf(sx);
        int y0 = (int)floorf(sy);
        float lx = sx - (float)x0;
        float ly = sy - (float)y0;
        float weights[4] = {(1.0f - lx) * (1.0f - ly), lx * (1.0f - ly), (1.0f - lx) * ly, lx * ly};
        int xs[4] = {x0, x0 + 1, x0, x0 + 1};
        int ys[4] = {y0, y0, y0 + 1, y0 + 1};

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (xs[k] >= 0 && xs[k] < W && ys[k] >= 0 && ys[k] < H) {
                int dst = ys[k] * W + xs[k];
                atomicAdd(gf_re + dst, weights[k] * gs_r);
                atomicAdd(gf_im + dst, weights[k] * gs_i);
            }
        }
    }
}

}  // namespace

std::vector<torch::Tensor> complex_deform_attn_fwd(
    torch::Tensor feat_re,
    torch::Tensor feat_im,
    torch::Tensor offsets,
    torch::Tensor attn_re,
    torch::Tensor attn_im
) {
    int B = feat_re.size(0), C = feat_re.size(1), H = feat_re.size(2), W = feat_re.size(3);
    int P = attn_re.size(1);
    auto out_re = torch::empty_like(feat_re);
    auto out_im = torch::empty_like(feat_im);

    int total = B * C * H * W;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    complex_deform_attn_fwd_kernel<<<blocks, threads>>>(
        feat_re.contiguous().data_ptr<float>(),
        feat_im.contiguous().data_ptr<float>(),
        offsets.contiguous().data_ptr<float>(),
        attn_re.contiguous().data_ptr<float>(),
        attn_im.contiguous().data_ptr<float>(),
        out_re.data_ptr<float>(),
        out_im.data_ptr<float>(),
        B, C, H, W, P
    );
    return {out_re, out_im};
}

std::vector<torch::Tensor> complex_deform_attn_bwd(
    torch::Tensor grad_out_re,
    torch::Tensor grad_out_im,
    torch::Tensor offsets,
    torch::Tensor attn_re,
    torch::Tensor attn_im
) {
    int B = grad_out_re.size(0), C = grad_out_re.size(1), H = grad_out_re.size(2), W = grad_out_re.size(3);
    int P = attn_re.size(1);
    auto gf_re = torch::zeros_like(grad_out_re);
    auto gf_im = torch::zeros_like(grad_out_im);

    int total = B * C * H * W;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    complex_deform_attn_bwd_kernel<<<blocks, threads>>>(
        grad_out_re.contiguous().data_ptr<float>(),
        grad_out_im.contiguous().data_ptr<float>(),
        offsets.contiguous().data_ptr<float>(),
        attn_re.contiguous().data_ptr<float>(),
        attn_im.contiguous().data_ptr<float>(),
        gf_re.data_ptr<float>(),
        gf_im.data_ptr<float>(),
        B, C, H, W, P
    );
    return {gf_re, gf_im};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("complex_deform_attn_fwd", &complex_deform_attn_fwd, "Complex-Valued SAR Deformable Attention Forward (CUDA)");
    m.def("complex_deform_attn_bwd", &complex_deform_attn_bwd, "Complex-Valued SAR Deformable Attention Wirtinger Backward (CUDA)");
}
