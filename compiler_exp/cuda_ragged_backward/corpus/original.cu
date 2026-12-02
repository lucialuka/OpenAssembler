#include <cuda_runtime.h>

// One independent thread per bag/channel; duplicates intentionally contend.
// Zero-initialization of dtable belongs to the complete backward region.
extern "C" __global__ void bag_mean_backward(
    const long long* indices, const long long* offsets, const float* dy,
    float* dtable, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int bag = i / width, col = i % width;
    long long start = offsets[bag], end = offsets[bag + 1];
    float value = dy[i] / float(end - start);
    for (long long p = start; p < end; ++p)
        atomicAdd(&dtable[indices[p] * width + col], value);
}
