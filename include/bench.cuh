#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));        \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

// Times a launch: warm-up runs, then `iters` timed runs, each after overwriting a buffer
// twice the L2 size so the launch reads from DRAM. Returns the median in microseconds.
class Bench {
public:
    Bench() {
        int l2 = 0;
        CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
        flush_bytes_ = 2 * (size_t)l2;
        CK(cudaMalloc(&flush_, flush_bytes_));
        CK(cudaEventCreate(&t0_));
        CK(cudaEventCreate(&t1_));
    }
    ~Bench() {
        cudaFree(flush_);
        cudaEventDestroy(t0_);
        cudaEventDestroy(t1_);
    }

    template <class F>
    float us(F&& launch, int iters = 20, int warmup = 3) {
        for (int i = 0; i < warmup; i++) launch();
        CK(cudaGetLastError());
        std::vector<float> t(iters);
        for (int i = 0; i < iters; i++) {
            CK(cudaMemsetAsync(flush_, i & 0xff, flush_bytes_));
            CK(cudaEventRecord(t0_));
            launch();
            CK(cudaEventRecord(t1_));
            CK(cudaEventSynchronize(t1_));
            CK(cudaEventElapsedTime(&t[i], t0_, t1_));
        }
        CK(cudaGetLastError());
        std::nth_element(t.begin(), t.begin() + iters / 2, t.end());
        return t[iters / 2] * 1000.0f;
    }

private:
    void* flush_ = nullptr;
    size_t flush_bytes_ = 0;
    cudaEvent_t t0_, t1_;
};
