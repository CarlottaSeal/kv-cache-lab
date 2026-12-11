#pragma once

#include "attn.cuh"
#include "bench.cuh"
#include <algorithm>
#include <random>
#include <vector>

inline std::vector<half> random_half(size_t n, std::mt19937& rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<half> v(n);
    for (auto& x : v) x = __float2half(u(rng));
    return v;
}

template <class T>
T* to_device(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// Page table for sequences of the given lengths: each gets ceil(len / PAGE) pages,
// drawn from a shuffled pool of total_pages (or in order when shuffle is false)
inline std::vector<int> page_table(const std::vector<int>& lens, int page_stride, int total_pages,
                                   std::mt19937& rng, bool shuffle = true) {
    std::vector<int> ids(total_pages);
    for (int i = 0; i < total_pages; i++) ids[i] = i;
    if (shuffle) std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<int> t(lens.size() * page_stride, 0);
    size_t next = 0;
    for (size_t b = 0; b < lens.size(); b++)
        for (int p = 0; p < (lens[b] + PAGE - 1) / PAGE; p++) t[b * page_stride + p] = ids[next++];
    return t;
}
