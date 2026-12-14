// CUDA C custom forward and backward kernels called from PyTorch model training.

extern "C" __global__ void rmsnorm_rows(
    const float* x,
    const float* w,
    float* out,
    int rows,
    int cols,
    float eps
) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * cols;
    float s = 0.0f;
    for (int j = lane; j < cols; j += 32) {
        float v = xr[j];
        s += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, o);
    }
    float r = rsqrtf(s / (float)cols + eps);
    for (int j = lane; j < cols; j += 32) {
        out[row * cols + j] = xr[j] * r * w[j];
    }
}

extern "C" __global__ void swiglu_fwd(
    const float* gate,
    const float* up,
    float* out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + __expf(-g));
        out[i] = (g * sig) * up[i];
    }
}

extern "C" __global__ void swiglu_bwd(
    const float* grad,
    const float* gate,
    const float* up,
    float* dgate,
    float* dup,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        float dy = grad[i];
        float sig = 1.0f / (1.0f + __expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dgate[i] = dy * u * dsilu;
        dup[i] = dy * silu;
    }
}
