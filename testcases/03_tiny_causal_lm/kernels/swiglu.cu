// SwiGLU gate for the feed-forward block: out = silu(gate) * up.
//
// A CUDA C/C++ kernel next to the Python ones. OpenAssembler runs `nvcc --ptx` on it and then
// compiles that PTX itself. `extern "C"` keeps the entry name `swiglu` instead of a mangled one.
extern "C" __global__ void swiglu(float* out, const float* gate, const float* up, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}
