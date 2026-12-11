// Decode attention against an FP32 CPU reference. The cache is filled through append_kv in
// several calls (a prefill chunk, a second chunk, then three single decode tokens per sequence);
// the reference runs on the dequantized cache (must match to FP16 rounding) and on the original
// FP16 values (the error quantization adds, reported).

#include "host_util.h"
#include <cfloat>
#include <cmath>

static std::vector<float> reference(const std::vector<half>& q, const std::vector<float>& kp,
                                    const std::vector<float>& vp, const std::vector<int>& pages, int page_stride,
                                    const std::vector<int>& lens, int kv_heads, int gqa, int D, float scale) {
    const int B = (int)lens.size(), nqh = kv_heads * gqa;
    std::vector<float> out((size_t)B * nqh * D);
    for (int b = 0; b < B; b++)
        for (int qh = 0; qh < nqh; qh++) {
            const int kvh = qh / gqa, L = lens[b];
            const half* qv = &q[((size_t)b * nqh + qh) * D];
            std::vector<float> s(L);
            float mx = -FLT_MAX;
            for (int t = 0; t < L; t++) {
                const size_t row = (((size_t)pages[b * page_stride + t / PAGE] * kv_heads + kvh) * PAGE + t % PAGE) * D;
                float acc = 0;
                for (int d = 0; d < D; d++) acc += __half2float(qv[d]) * scale * kp[row + d];
                s[t] = acc;
                mx = std::max(mx, acc);
            }
            double sum = 0;
            std::vector<double> o(D, 0.0);
            for (int t = 0; t < L; t++) {
                const double p = std::exp((double)s[t] - mx);
                sum += p;
                const size_t row = (((size_t)pages[b * page_stride + t / PAGE] * kv_heads + kvh) * PAGE + t % PAGE) * D;
                for (int d = 0; d < D; d++) o[d] += p * vp[row + d];
            }
            for (int d = 0; d < D; d++) out[((size_t)b * nqh + qh) * D + d] = (float)(o[d] / sum);
        }
    return out;
}

static bool g_tc = false;   // tensor-core kernel

static bool run_case(KvType type, int D, std::vector<int> lens, std::mt19937& rng, int gqa = 4) {
    const int kv_heads = 8, nqh = kv_heads * gqa, B = (int)lens.size();
    const int max_len = *std::max_element(lens.begin(), lens.end());
    const int page_stride = (max_len + PAGE - 1) / PAGE;
    int total_pages = 0;
    for (int L : lens) total_pages += (L + PAGE - 1) / PAGE;
    total_pages += 7;   // unused pages in the pool too
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t slots = (size_t)total_pages * kv_heads * PAGE;

    std::vector<int> seq, pos;
    for (int b = 0; b < B; b++)
        for (int t = 0; t < lens[b]; t++) seq.push_back(b), pos.push_back(t);
    const int n = (int)seq.size();
    auto q = random_half((size_t)B * nqh * D, rng);
    auto kn = random_half((size_t)n * kv_heads * D, rng, -2.0f, 2.0f);
    auto vn = random_half(kn.size(), rng);
    auto pages = page_table(lens, page_stride, total_pages, rng);

    half *d_q = to_device(q), *d_out;
    int *d_pages = to_device(pages), *d_lens = to_device(lens);
    PagedKV kv = alloc_cache(slots, kv_heads, D, type, B);
    kv.pages = d_pages, kv.page_stride = page_stride, kv.lens = d_lens, kv.gqa = gqa;
    CK(cudaMalloc(&d_out, q.size() * sizeof(half)));
    // Call c appends, of every sequence, the positions in [lo, hi) of its own length
    auto phase = [&](int c, int L) {
        const int cut0 = std::max(0, L - 40), cut1 = std::max(0, L - 3);
        const int bounds[6] = {0, cut0 / 2, cut1, std::max(cut1, L - 2), std::max(cut1, L - 1), L};
        return std::pair{bounds[c], bounds[c + 1]};
    };
    for (int c = 0; c < 5; c++) {
        std::vector<int> cs, cp;
        std::vector<half> ck, cv;
        for (int i = 0; i < n; i++) {
            const auto [lo, hi] = phase(c, lens[seq[i]]);
            if (pos[i] < lo || pos[i] >= hi) continue;
            cs.push_back(seq[i]), cp.push_back(pos[i]);
            ck.insert(ck.end(), kn.begin() + (size_t)i * kv_heads * D, kn.begin() + (size_t)(i + 1) * kv_heads * D);
            cv.insert(cv.end(), vn.begin() + (size_t)i * kv_heads * D, vn.begin() + (size_t)(i + 1) * kv_heads * D);
        }
        if (cs.empty()) continue;
        half *d_kn = to_device(ck), *d_vn = to_device(cv);
        int *d_seq = to_device(cs), *d_pos = to_device(cp);
        append_kv(kv, d_kn, d_vn, d_seq, d_pos, (int)cs.size());
        CK(cudaDeviceSynchronize());
        for (void* p : {(void*)d_kn, (void*)d_vn, (void*)d_seq, (void*)d_pos}) cudaFree(p);
    }
    decode_attn(d_out, d_q, kv, B, max_len, scale, g_tc);
    CK(cudaDeviceSynchronize());
    std::vector<half> got(q.size());
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half), cudaMemcpyDeviceToHost));

    auto kq = dequantize(kv, false, slots, pages, lens), vq = dequantize(kv, true, slots);
    // The original values at the same pool rows
    std::vector<float> k0(slots * D, 0.0f), v0(slots * D, 0.0f);
    for (int i = 0; i < n; i++)
        for (int h = 0; h < kv_heads; h++) {
            const size_t row =
                (((size_t)pages[seq[i] * page_stride + pos[i] / PAGE] * kv_heads + h) * PAGE + pos[i] % PAGE) * D;
            for (int d = 0; d < D; d++) {
                k0[row + d] = __half2float(kn[((size_t)i * kv_heads + h) * D + d]);
                v0[row + d] = __half2float(vn[((size_t)i * kv_heads + h) * D + d]);
            }
        }

    auto ref = reference(q, kq, vq, pages, page_stride, lens, kv_heads, gqa, D, scale);
    auto ideal = reference(q, k0, v0, pages, page_stride, lens, kv_heads, gqa, D, scale);
    float worst = 0, peak = 0, qerr = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        worst = std::max(worst, std::fabs(__half2float(got[i]) - ref[i]));
        qerr = std::max(qerr, std::fabs(__half2float(got[i]) - ideal[i]));
        peak = std::max(peak, std::fabs(ref[i]));
    }
    // FP16 output rounding is 2^-11 relative; allow a few ulps of the largest value
    const bool ok = worst <= 4e-3f * std::max(peak, 1e-3f);
    printf("  %-4s %-4s D=%3d G=%-2d B=%-2d lens=[", g_tc ? "tc" : "simt", kv_name(type), D, gqa, B);
    for (int i = 0; i < std::min(B, 4); i++) printf("%s%d", i ? "," : "", lens[i]);
    printf("%s] splits=%-3d err %.2e  vs fp16 input %.2e (peak %.3f)  %s\n", B > 4 ? ",..." : "",
           decode_attn_splits(B, kv_heads, max_len), worst, qerr, peak, ok ? "ok" : "FAIL");
    free_cache(kv);
    for (void* p : {(void*)d_q, (void*)d_out, (void*)d_pages, (void*)d_lens}) cudaFree(p);
    return ok;
}

int main() {
    std::mt19937 rng(7);
    int fails = 0;
    for (bool tc : {false, true})
    for (KvType type : {KvType::FP16, KvType::INT8, KvType::FP8, KvType::KIVI4})
        for (int D : {64, 128}) {
            if (type == KvType::KIVI4 && !tc) continue;   // tensor cores only
            g_tc = tc;
            fails += !run_case(type, D, {1}, rng);
            fails += !run_case(type, D, {31}, rng);
            fails += !run_case(type, D, {32}, rng);
            fails += !run_case(type, D, {33}, rng);
            fails += !run_case(type, D, {64}, rng);
            fails += !run_case(type, D, {1000}, rng);
            fails += !run_case(type, D, {4096, 17, 1, 2049}, rng);
            fails += !run_case(type, D, {8191}, rng);
            fails += !run_case(type, D, std::vector<int>(16, 300), rng);
            fails += !run_case(type, D, {2049, 33}, rng, 8);
            fails += !run_case(type, D, {2049, 33}, rng, 16);
            fails += !run_case(type, D, {4096, 17, 1, 2049}, rng, 16);
        }
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
