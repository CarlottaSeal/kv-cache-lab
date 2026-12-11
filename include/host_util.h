#pragma once

#include "attn.cuh"
#include "bench.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <random>
#include <utility>
#include <vector>

// K/V pools (zeroed) and scales for `slots` rows; the caller fills in the page table and lens.
// batch sizes KIVI4's FP16 residual.
inline PagedKV alloc_cache(size_t slots, int kv_heads, int D, KvType type, int batch = 0) {
    PagedKV kv{};
    const bool kivi = type == KvType::KIVI4;
    const size_t bytes = slots * D / 2 * kv_pair_bytes(type);
    const size_t ks = kivi ? slots / PAGE * 2 * D * sizeof(half) : slots * sizeof(float);
    const size_t res = kivi ? (size_t)batch * kv_heads * PAGE * D * sizeof(half) : 0;
    for (auto [p, n] : std::initializer_list<std::pair<void**, size_t>>{{&kv.k, bytes}, {&kv.v, bytes}, {&kv.k_scale, ks}, {&kv.v_scale, slots * 4},
                        {(void**)&kv.k_res, res}}) {
        if (!n) continue;
        CK(cudaMalloc(p, n));
        CK(cudaMemset(*p, 0, n));
    }
    kv.kv_heads = kv_heads, kv.head_dim = D, kv.type = type;
    return kv;
}

inline void free_cache(PagedKV& kv) {
    for (void* p : {kv.k, kv.v, kv.k_scale, kv.v_scale, (void*)kv.k_res}) cudaFree(p);
}

template <class T>
std::vector<T> to_host(const void* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// A pool copied back to the host as floats (value · scale for INT8 / FP8). For KIVI4, K rows of
// a sequence's partial last page come from k_res, so this needs the page table and lens.
inline std::vector<float> dequantize(const PagedKV& kv, bool is_v, size_t slots, const std::vector<int>& pages = {},
                                     const std::vector<int>& lens = {}) {
    const int D = kv.head_dim, H = kv.kv_heads;
    const auto raw = to_host<unsigned char>(is_v ? kv.v : kv.k, slots * D / 2 * kv_pair_bytes(kv.type));
    std::vector<float> out(slots * D);
    if (kv.type == KvType::KIVI4) {
        auto nib = [&](size_t i) { return (float)((raw[i / 2] >> (4 * (i % 2))) & 15); };
        if (is_v) {
            const auto sm = to_host<half>(kv.v_scale, slots * 2);
            for (size_t i = 0; i < out.size(); i++)
                out[i] = nib(i) * __half2float(sm[i / D * 2]) + __half2float(sm[i / D * 2 + 1]);
            return out;
        }
        const auto sm = to_host<half>(kv.k_scale, slots / PAGE * 2 * D);
        for (size_t i = 0; i < out.size(); i++) {
            const size_t ph = i / (PAGE * D), d = i % D;
            out[i] = nib(i) * __half2float(sm[ph * 2 * D + d]) + __half2float(sm[ph * 2 * D + D + d]);
        }
        const auto res = to_host<half>(kv.k_res, lens.size() * H * PAGE * D);
        for (size_t b = 0; b < lens.size(); b++) {
            if (lens[b] % PAGE == 0) continue;
            const int pg = pages[b * kv.page_stride + lens[b] / PAGE];
            for (int h = 0; h < H; h++)
                for (int i = 0; i < PAGE * D; i++)
                    out[((size_t)pg * H + h) * PAGE * D + i] = __half2float(res[(b * H + h) * PAGE * D + i]);
        }
        return out;
    }
    const auto s = to_host<float>(is_v ? kv.v_scale : kv.k_scale, slots);
    for (size_t i = 0; i < out.size(); i++) {
        if (kv.type == KvType::FP16) {
            out[i] = __half2float(reinterpret_cast<const half*>(raw.data())[i]);
        } else if (kv.type == KvType::INT8) {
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
