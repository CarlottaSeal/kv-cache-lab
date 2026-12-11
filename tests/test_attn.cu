// Decode attention against an FP32 CPU reference on the same FP16 inputs.

#include "host_util.h"
#include <cfloat>
#include <cmath>

static std::vector<float> reference(const std::vector<half>& q, const std::vector<half>& kp,
                                    const std::vector<half>& vp, const std::vector<int>& pages, int page_stride,
                                    const std::vector<int>& lens, int kv_heads, int D, float scale) {
    const int B = (int)lens.size(), nqh = kv_heads * GQA;
    std::vector<float> out((size_t)B * nqh * D);
    for (int b = 0; b < B; b++)
        for (int qh = 0; qh < nqh; qh++) {
            const int kvh = qh / GQA, L = lens[b];
            const half* qv = &q[((size_t)b * nqh + qh) * D];
            std::vector<float> s(L);
            float mx = -FLT_MAX;
            for (int t = 0; t < L; t++) {
                const size_t row = (((size_t)pages[b * page_stride + t / PAGE] * kv_heads + kvh) * PAGE + t % PAGE) * D;
                float acc = 0;
                for (int d = 0; d < D; d++) acc += __half2float(qv[d]) * scale * __half2float(kp[row + d]);
                s[t] = acc;
                mx = std::max(mx, acc);
            }
            double sum = 0;
            std::vector<double> o(D, 0.0);
            for (int t = 0; t < L; t++) {
                const double p = std::exp((double)s[t] - mx);
                sum += p;
                const size_t row = (((size_t)pages[b * page_stride + t / PAGE] * kv_heads + kvh) * PAGE + t % PAGE) * D;
                for (int d = 0; d < D; d++) o[d] += p * __half2float(vp[row + d]);
            }
            for (int d = 0; d < D; d++) out[((size_t)b * nqh + qh) * D + d] = (float)(o[d] / sum);
        }
    return out;
}

static bool run_case(int D, std::vector<int> lens, std::mt19937& rng) {
    const int kv_heads = 8, nqh = kv_heads * GQA, B = (int)lens.size();
    const int max_len = *std::max_element(lens.begin(), lens.end());
    const int page_stride = (max_len + PAGE - 1) / PAGE;
    int total_pages = 0;
    for (int L : lens) total_pages += (L + PAGE - 1) / PAGE;
    total_pages += 7;   // unused pages in the pool too
    const float scale = 1.0f / std::sqrt((float)D);

    auto q = random_half((size_t)B * nqh * D, rng);
    auto kp = random_half((size_t)total_pages * kv_heads * PAGE * D, rng, -2.0f, 2.0f);
    auto vp = random_half(kp.size(), rng);
    auto pages = page_table(lens, page_stride, total_pages, rng);

    half *d_q = to_device(q), *d_k = to_device(kp), *d_v = to_device(vp), *d_out;
    int *d_pages = to_device(pages), *d_lens = to_device(lens);
    CK(cudaMalloc(&d_out, q.size() * sizeof(half)));
    PagedKV kv{d_k, d_v, d_pages, page_stride, d_lens, kv_heads, D};
    decode_attn_fp16(d_out, d_q, kv, B, max_len, scale);
    CK(cudaDeviceSynchronize());
    std::vector<half> got(q.size());
    CK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half), cudaMemcpyDeviceToHost));

    auto ref = reference(q, kp, vp, pages, page_stride, lens, kv_heads, D, scale);
    float worst = 0, peak = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        worst = std::max(worst, std::fabs(__half2float(got[i]) - ref[i]));
        peak = std::max(peak, std::fabs(ref[i]));
    }
    // FP16 output rounding is 2^-11 relative; allow a few ulps of the largest value
    const bool ok = worst <= 4e-3f * std::max(peak, 1e-3f);
    printf("  D=%3d B=%d lens=[", D, B);
    for (int i = 0; i < B; i++) printf("%s%d", i ? "," : "", lens[i]);
    printf("] splits=%d  max err %.2e (peak %.3f)  %s\n", decode_attn_splits(B, kv_heads, max_len), worst, peak,
           ok ? "ok" : "FAIL");
    for (void* p : {(void*)d_q, (void*)d_k, (void*)d_v, (void*)d_out, (void*)d_pages, (void*)d_lens}) cudaFree(p);
    return ok;
}

int main() {
    std::mt19937 rng(7);
    int fails = 0;
    for (int D : {64, 128}) {
        fails += !run_case(D, {1}, rng);
        fails += !run_case(D, {31}, rng);
        fails += !run_case(D, {32}, rng);
        fails += !run_case(D, {33}, rng);
        fails += !run_case(D, {1000}, rng);
        fails += !run_case(D, {4096, 17, 1, 2049}, rng);
        fails += !run_case(D, {8191}, rng);
        fails += !run_case(D, std::vector<int>(16, 300), rng);
    }
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
