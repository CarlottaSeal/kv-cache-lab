#pragma once

#include "attn.cuh"
#include "bench.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <random>
#include <vector>

// K/V pools (zeroed) and scales for `slots` rows; the caller fills in the page table and lens
inline PagedKV alloc_cache(size_t slots, int kv_heads, int D, KvType type) {
    PagedKV kv{};
    const size_t bytes = slots * D * kv_elem_bytes(type);
    CK(cudaMalloc(&kv.k, bytes));
    CK(cudaMalloc(&kv.v, bytes));
    CK(cudaMemset(kv.k, 0, bytes));
    CK(cudaMemset(kv.v, 0, bytes));
    CK(cudaMalloc(&kv.k_scale, slots * sizeof(float)));
    CK(cudaMalloc(&kv.v_scale, slots * sizeof(float)));
    CK(cudaMemset(kv.k_scale, 0, slots * sizeof(float)));
    CK(cudaMemset(kv.v_scale, 0, slots * sizeof(float)));
    kv.kv_heads = kv_heads, kv.head_dim = D, kv.type = type;
    return kv;
}

inline void free_cache(PagedKV& kv) {
    for (void* p : {kv.k, kv.v, (void*)kv.k_scale, (void*)kv.v_scale}) cudaFree(p);
}

// A pool copied back to the host as floats (value · scale for the quantized types)
inline std::vector<float> dequantize(const void* pool, const float* scale, size_t slots, int D, KvType type) {
    std::vector<unsigned char> raw(slots * D * kv_elem_bytes(type));
    std::vector<float> s(slots), out(slots * D);
    CK(cudaMemcpy(raw.data(), pool, raw.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.data(), scale, slots * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out.size(); i++) {
        if (type == KvType::FP16) {
            out[i] = __half2float(reinterpret_cast<const half*>(raw.data())[i]);
        } else if (type == KvType::INT8) {
            out[i] = (float)(signed char)raw[i] * s[i / D];
        } else {
            __nv_fp8_e4m3 f;
            f.__x = raw[i];
            out[i] = (float)f * s[i / D];
        }
    }
    return out;
}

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
