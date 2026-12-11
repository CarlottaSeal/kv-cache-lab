// Decode attention timing over batch × context length for FP16, INT8, FP8 and KIVI4 caches.
// Bandwidth counts the K/V bytes read (scales included); %ceil is against the sequential-read
// rate from read_bw (829 GB/s on this GPU), speedup against FP16 at the same shape. Every L is
// a multiple of 32, so KIVI4 never reads an FP16 residual page here.
//   bench_attn [--contig] [--gqa N] [--simt] [D B L]
//   pages in order instead of shuffled; Q heads per KV head (4); CUDA-core kernel (KIVI4 has
//   only the tensor-core one); one shape only

#include "host_util.h"
#include <cmath>
#include <cstring>

int main(int argc, char** argv) {
    int a = 1, gqa = 4;
    const bool contig = argc > a && !strcmp(argv[a], "--contig");
    a += contig;
    if (argc > a + 1 && !strcmp(argv[a], "--gqa")) gqa = atoi(argv[a + 1]), a += 2;
    const bool tc = !(argc > a && !strcmp(argv[a], "--simt"));
    a += !tc;
    const int only_d = argc > a + 2 ? atoi(argv[a]) : 0;
    const int only_b = only_d ? atoi(argv[a + 1]) : 0, only_l = only_d ? atoi(argv[a + 2]) : 0;
    const float ceiling = 829.0f;
    const int kv_heads = 8, nqh = kv_heads * gqa;
    const size_t max_tokens = 1u << 20;

    std::mt19937 rng(1);
    void *d_k, *d_v, *d_ks, *d_vs;
    half* d_res;
    const size_t slots = max_tokens * kv_heads, pool_bytes = slots * 128 * sizeof(half);
    const size_t ks_bytes = slots * 16;   // KIVI4 K: 2 · 128 halves per 32 slots
    const size_t res_bytes = 64 * kv_heads * PAGE * 128 * sizeof(half);
    CK(cudaMalloc(&d_k, pool_bytes));
    CK(cudaMalloc(&d_v, pool_bytes));
    CK(cudaMalloc(&d_ks, ks_bytes));
    CK(cudaMalloc(&d_vs, slots * sizeof(float)));
    CK(cudaMalloc(&d_res, res_bytes));
    CK(cudaMemset(d_k, 0x22, pool_bytes));
    CK(cudaMemset(d_v, 0x22, pool_bytes));
    CK(cudaMemset(d_ks, 0x22, ks_bytes));
    CK(cudaMemset(d_vs, 0x22, slots * sizeof(float)));
    CK(cudaMemset(d_res, 0x22, res_bytes));
    half *d_q, *d_out;
    CK(cudaMalloc(&d_q, 64 * nqh * 128 * sizeof(half)));
    CK(cudaMalloc(&d_out, 64 * nqh * 128 * sizeof(half)));
    CK(cudaMemset(d_q, 0x22, 64 * nqh * 128 * sizeof(half)));

    Bench bench;
    printf("pages %s, gqa %d, %s\n%4s %3s %7s %6s | %8s %5s | %8s %5s %5s | %8s %5s %5s | %8s %5s %5s\n",
           contig ? "in order" : "shuffled", gqa, tc ? "tensor cores" : "CUDA cores", "D", "B", "L", "splits",
           "fp16 us", "%ceil", "int8 us", "x", "%ceil", "fp8 us", "x", "%ceil", "kivi4 us", "x", "%ceil");
    for (int D : {64, 128})
        for (int B : {1, 4, 16, 64})
            for (int L : {1024, 4096, 16384, 32768, 65536, 131072}) {
                if ((size_t)B * L > max_tokens) continue;
                if (only_d && (D != only_d || B != only_b || L != only_l)) continue;
                std::vector<int> lens(B, L);
                const int page_stride = (L + PAGE - 1) / PAGE;
                auto pages = page_table(lens, page_stride, B * page_stride, rng, !contig);
                int *d_pages = to_device(pages), *d_lens = to_device(lens);
                const float scale = 1.0f / std::sqrt((float)D);
                printf("%4d %3d %7d %6d", D, B, L, decode_attn_splits(B, kv_heads, L));
                float t16 = 0;
                for (KvType type : {KvType::FP16, KvType::INT8, KvType::FP8, KvType::KIVI4}) {
                    PagedKV kv{d_k, d_v, d_ks, d_vs, d_pages, page_stride, d_lens, kv_heads, D, type, gqa, d_res};
                    const float t = bench.us([&] { decode_attn(d_out, d_q, kv, B, L, scale, tc); });
                    // K and V bytes per token per head, scales included
                    const int bytes = type == KvType::FP16 ? 4 * D : type == KvType::KIVI4 ? D + D / 8 + 4 : 2 * (D + 4);
                    const double gbs = (double)B * L * kv_heads * bytes / (t * 1e3);
                    if (type == KvType::FP16) {
                        t16 = t;
                        printf(" | %8.1f %4.0f%%", t, 100.0 * gbs / ceiling);
                    } else {
                        printf(" | %8.1f %5.2f %4.0f%%", t, t16 / t, 100.0 * gbs / ceiling);
                    }
                }
                printf("\n");
                cudaFree(d_pages);
                cudaFree(d_lens);
            }
    return 0;
}
