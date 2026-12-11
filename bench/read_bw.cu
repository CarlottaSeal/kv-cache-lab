// Ceiling for the attention kernels: a plain sequential read of N bytes, 16 bytes per load.

#include "bench.cuh"

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) *out = acc;   // keeps the loads
}

int main() {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("%s, %d SMs, L2 %d MB\n", prop.name, sms, prop.l2CacheSize >> 20);

    const size_t max_bytes = 2048ull << 20;
    uint4* buf;
    unsigned* out;
    CK(cudaMalloc(&buf, max_bytes));
    CK(cudaMemset(buf, 1, max_bytes));
    CK(cudaMalloc(&out, sizeof(unsigned)));

    Bench bench;
    printf("%10s %10s %10s\n", "MB", "us", "GB/s");
    for (size_t mb : {8, 16, 32, 64, 128, 256, 512, 1024, 2048}) {
        const size_t bytes = mb << 20, n = bytes / sizeof(uint4);
        float best = 0, best_us = 0;
        for (int per_sm : {4, 8, 16}) {
            float t = bench.us([&] { read_kernel<<<sms * per_sm, 256>>>(buf, n, out); });
            float gbs = bytes / (t * 1e3f);
            if (gbs > best) best = gbs, best_us = t;
        }
        printf("%10zu %10.1f %10.1f\n", mb, best_us, best);
    }
    cudaFree(buf);
    cudaFree(out);
    return 0;
}
