// Row-wise CUDA C kernels called from the model through openassembler.ops.custom_op.

// out[r, :] = x[r, :] * rsqrt(mean(x[r, :]^2) + eps) * w. One warp (32 threads) per row;
// the sum of squares is reduced with warp shuffles.
extern "C" __global__ void rmsnorm_rows(const float* x, const float* w, float* out,
                                        int rows, int cols, float eps) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * cols;
    float s = 0.f;
    for (int j = lane; j < cols; j += 32) { float v = xr[j]; s += v * v; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    float r = rsqrtf(s / cols + eps);
    for (int j = lane; j < cols; j += 32) out[row * cols + j] = xr[j] * r * w[j];
}

// out[r, :] = softmax(x[r, :]). One block per row; blockDim.x floats of dynamic shared
// memory hold the max and sum reductions.
extern "C" __global__ void softmax_rows(const float* x, float* out, int rows, int cols) {
    extern __shared__ float red[];
    int row = blockIdx.x, t = threadIdx.x;
    const float* xr = x + row * cols;
    float m = -3.0e38f;
    for (int j = t; j < cols; j += blockDim.x) m = fmaxf(m, xr[j]);
    red[t] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = t; j < cols; j += blockDim.x) sum += expf(xr[j] - m);
    red[t] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    sum = red[0];
    for (int j = t; j < cols; j += blockDim.x) out[row * cols + j] = expf(xr[j] - m) / sum;
}
