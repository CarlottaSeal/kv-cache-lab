// Decode attention timing over batch × context length. Bandwidth counts the K/V bytes
// read; the ceiling is the sequential-read rate from read_bw (829 GB/s on this GPU).
//   bench_attn [--contig]   pages in order instead of shuffled

#include "host_util.h"
#include <cmath>
#include <cstring>

int main(int argc, char** argv) {
    const bool contig = argc > 1 && !strcmp(argv[1], "--contig");
    const float ceiling = 829.0f;
    const int kv_heads = 8, nqh = kv_heads * GQA;
    const size_t max_tokens = 1u << 20;

    std::mt19937 rng(1);
    void *d_k, *d_v;
    const size_t pool_bytes = max_tokens * kv_heads * 128 * sizeof(half);
    CK(cudaMalloc(&d_k, pool_bytes));
    CK(cudaMalloc(&d_v, pool_bytes));
    CK(cudaMemset(d_k, 0x22, pool_bytes));
    CK(cudaMemset(d_v, 0x22, pool_bytes));
    half *d_q, *d_out;
    CK(cudaMalloc(&d_q, 64 * nqh * 128 * sizeof(half)));
    CK(cudaMalloc(&d_out, 64 * nqh * 128 * sizeof(half)));
    CK(cudaMemset(d_q, 0x22, 64 * nqh * 128 * sizeof(half)));

    Bench bench;
    printf("pages %s\n%4s %3s %7s %6s %9s %8s %6s\n", contig ? "in order" : "shuffled", "D", "B", "L", "splits",
           "us", "GB/s", "%ceil");
    for (int D : {64, 128})
        for (int B : {1, 4, 16, 64})
            for (int L : {1024, 4096, 16384, 32768, 65536, 131072}) {
                if ((size_t)B * L > max_tokens) continue;
                std::vector<int> lens(B, L);
                const int page_stride = (L + PAGE - 1) / PAGE;
                const int total_pages = B * page_stride;
                auto pages = page_table(lens, page_stride, total_pages, rng, !contig);
                int *d_pages = to_device(pages), *d_lens = to_device(lens);
                PagedKV kv{d_k, d_v, d_pages, page_stride, d_lens, kv_heads, D};
                const float scale = 1.0f / std::sqrt((float)D);
                const float t = bench.us([&] { decode_attn_fp16(d_out, d_q, kv, B, L, scale); });
                const double bytes = 2.0 * B * L * kv_heads * D * sizeof(half);
                const double gbs = bytes / (t * 1e3);
                printf("%4d %3d %7d %6d %9.1f %8.1f %5.0f%%\n", D, B, L, decode_attn_splits(B, kv_heads, L), t, gbs,
                       100.0 * gbs / ceiling);
                cudaFree(d_pages);
                cudaFree(d_lens);
            }
    return 0;
}
