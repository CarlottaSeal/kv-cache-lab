// Appends K/V tokens through append_kv into INT8, FP8 and KIVI4 caches and writes inputs and
// the resulting bytes and scales for scripts/check_quant.py to compare against PyTorch. KIVI4
// is appended as tokens 0..499, 500..516, then one token per call, so most pages are finished
// from the FP16 residual.
//   quant_dump <out.bin> <head_dim>
// Rows: Gaussian with a few large channels, all-zero, tiny (FP16 subnormal), and rows whose
// scale comes out exactly 1 so values sit on INT8 / FP8 rounding ties.

#include "host_util.h"
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: quant_dump <out.bin> <head_dim>\n");
        return 1;
    }
    const int D = atoi(argv[2]), H = 8, n = 1000;
    const int npages = (n + PAGE - 1) / PAGE;
    const size_t slots = (size_t)npages * H * PAGE;

    std::mt19937 rng(3);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<half> kn((size_t)n * H * D), vn(kn.size());
    for (size_t r = 0; r < (size_t)n * H; r++) {
        const int t = (int)(r / H);
        for (int i = 0; i < 2; i++) {
            half* x = (i ? vn.data() : kn.data()) + r * D;
            for (int d = 0; d < D; d++) {
                float v = g(rng);
                if (d % 17 == 3) v *= 20.0f;   // outlier channels
                if (t % 50 == 7) v = 0.0f;
                if (t % 50 == 9) v *= 1e-6f;
                if (t % 50 == 11) v = d == 0 ? 127.0f : (d % 8 - 4) + 0.5f;                 // INT8 ties
                if (t % 50 == 13) v = d == 0 ? 448.0f : 1.0f + (2 * (d % 8) + 1) / 16.0f;  // FP8 ties
                if (t % 50 == 15) v = d == 0 ? 448.0f : (d % 4) * 0.0009765625f;          // FP8 subnormals
                x[d] = __float2half(v);
            }
        }
    }
    std::vector<int> seq(n, 0), pos(n), lens{n}, pages(npages);
    for (int i = 0; i < n; i++) pos[i] = i;
    for (int p = 0; p < npages; p++) pages[p] = p;

    half *d_kn = to_device(kn), *d_vn = to_device(vn);
    int *d_seq = to_device(seq), *d_pos = to_device(pos), *d_pages = to_device(pages), *d_lens = to_device(lens);

    FILE* f = fopen(argv[1], "wb");
    const int hdr[3] = {n, H, D};
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(kn.data(), sizeof(half), kn.size(), f);
    fwrite(vn.data(), sizeof(half), vn.size(), f);
    for (KvType type : {KvType::INT8, KvType::FP8}) {
        PagedKV kv = alloc_cache(slots, H, D, type);
        kv.pages = d_pages, kv.page_stride = npages, kv.lens = d_lens;
        append_kv(kv, d_kn, d_vn, d_seq, d_pos, n);
        CK(cudaDeviceSynchronize());
        std::vector<unsigned char> buf(slots * D);
        std::vector<float> s(slots);
        for (void* pool : {kv.k, kv.v}) {
            CK(cudaMemcpy(buf.data(), pool, buf.size(), cudaMemcpyDeviceToHost));
            fwrite(buf.data(), 1, buf.size(), f);
        }
        for (void* sc : {kv.k_scale, kv.v_scale}) {
            CK(cudaMemcpy(s.data(), sc, s.size() * sizeof(float), cudaMemcpyDeviceToHost));
            fwrite(s.data(), sizeof(float), s.size(), f);
        }
        free_cache(kv);
    }
    {
        PagedKV kv = alloc_cache(slots, H, D, KvType::KIVI4, 1);
        kv.pages = d_pages, kv.page_stride = npages, kv.lens = d_lens;
        for (int a = 0; a < n;) {
            const int b = a == 0 ? 500 : a == 500 ? 517 : a + 1;
            append_kv(kv, d_kn + (size_t)a * H * D, d_vn + (size_t)a * H * D, d_seq + a, d_pos + a, b - a);
            a = b;
        }
        CK(cudaDeviceSynchronize());
        auto put = [&](const void* d, size_t bytes) {
            const auto h = to_host<unsigned char>(d, bytes);
            fwrite(h.data(), 1, bytes, f);
        };
        put(kv.k, slots * D / 2);
        put(kv.v, slots * D / 2);
        put(kv.k_scale, slots / PAGE * 2 * D * sizeof(half));
        put(kv.v_scale, slots * 2 * sizeof(half));
        put(kv.k_res, (size_t)H * PAGE * D * sizeof(half));
        free_cache(kv);
    }
    fclose(f);
    printf("wrote %s: %d tokens, %d heads, head_dim %d\n", argv[1], n, H, D);
    return 0;
}
