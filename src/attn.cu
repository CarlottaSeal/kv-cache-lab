// Paged split-KV decode attention over FP16, INT8 or FP8 K/V, and the append that quantizes.
//
// split kernel, grid (kv_head, split, batch), 4 warps: the block owns one KV head, the G
// Q heads, and a run of pages; each warp takes one page (32 positions) at a time.
//   scores  lane j: K row j of the page · q for the 4 heads (q·scale in smem), times K's scale
//   softmax per-head running (m, l) per warp, warp max/sum by shuffles
//   P·V     lane owns head_dim/32 dims, reads one V row per position; p·(V's scale) goes
//           through smem and is read 4 rows at a time
// The 4 warps are merged in smem; the block writes its (m, l, unnormalized O).
// merge kernel, grid (q_head, batch): rescales and sums the splits in order.

#include "attn.cuh"
#include "bench.cuh"
#include <cfloat>
#include <cuda_fp8.h>

namespace {

constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Element formats: SZ bytes each; cvt turns a 32-bit word into its 4 / SZ values
struct F16 {
    static constexpr int SZ = 2;
    __device__ static void cvt(unsigned w, float* f) {
        const float2 x = __half22float2(*reinterpret_cast<const half2*>(&w));
        f[0] = x.x, f[1] = x.y;
    }
};
struct I8 {
    static constexpr int SZ = 1;
    __device__ static void cvt(unsigned w, float* f) {
#pragma unroll
        for (int i = 0; i < 4; i++) f[i] = (float)(signed char)(w >> (8 * i));
    }
};
struct F8 {
    static constexpr int SZ = 1;
    __device__ static void cvt(unsigned w, float* f) {
        const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffff), __NV_E4M3);
        const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&lo));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&hi));
        f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
    }
};

// A lane's slice of one V row: VEC values of SZ bytes
template <int BYTES> struct Raw;
template <> struct Raw<2> { using T = unsigned short; __device__ static unsigned word(T r, int) { return r; } };
template <> struct Raw<4> { using T = unsigned; __device__ static unsigned word(T r, int) { return r; } };
template <> struct Raw<8> { using T = uint2; __device__ static unsigned word(T r, int i) { return i ? r.y : r.x; } };

template <int D, int G, class E>
__global__ void __launch_bounds__(THREADS)
split_kernel(const half* __restrict__ q, const char* __restrict__ kpool, const char* __restrict__ vpool,
             const float* __restrict__ kscale, const float* __restrict__ vscale, const int* __restrict__ pages,
             int page_stride, const int* __restrict__ lens, int kv_heads, int pages_per_split, float scale,
             float* __restrict__ o_part, float* __restrict__ ml_part) {
    constexpr int SZ = E::SZ;
    constexpr bool QUANT = SZ == 1;
    constexpr int VEC = D / 32;               // dims per lane in P·V
    constexpr int KC = D * SZ / 16;           // uint4 per K row
    constexpr int PER_WORD = 4 / SZ;
    using VR = Raw<VEC * SZ>;
    const int kvh = blockIdx.x, split = blockIdx.y, nsplit = gridDim.y, b = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nqh = kv_heads * G, qh0 = kvh * G;
    const int len = lens[b];
    const int p0 = split * pages_per_split;
    const int p1 = min((len + PAGE - 1) / PAGE, p0 + pages_per_split);

    // K/V of a page live in registers: lane j holds K row j (and its scale), and its VEC dims
    // of every V row (and V row j's scale). The next page's K is issued once the scores are
    // done, its V once P·V is done.
    uint4 kr[KC];
    typename VR::T vr[PAGE];
    [[maybe_unused]] float ks = 1.0f, vs = 1.0f;
    auto rows = [&](int p) { return min(PAGE, len - p * PAGE); };
    auto base = [&](int p) { return ((size_t)pages[b * page_stride + p] * kv_heads + kvh) * PAGE; };
    auto load_k = [&](size_t row0, int n) {
        const uint4* src = reinterpret_cast<const uint4*>(kpool + ((row0 + lane) * D) * SZ);
#pragma unroll
        for (int c = 0; c < KC; c++) kr[c] = lane < n ? __ldg(src + c) : uint4{};
        if constexpr (QUANT) ks = lane < n ? __ldg(kscale + row0 + lane) : 0.0f;
    };
    auto load_v = [&](size_t row0, int n) {
        const auto* src = reinterpret_cast<const typename VR::T*>(vpool + (row0 * D + lane * VEC) * SZ);
#pragma unroll
        for (int j = 0; j < PAGE; j++) vr[j] = j < n ? __ldg(src + j * (D / VEC)) : typename VR::T{};
        if constexpr (QUANT) vs = lane < n ? __ldg(vscale + row0 + lane) : 0.0f;
    };

    int p = p0 + warp;
    if (p < p1) {
        const size_t row0 = base(p);
        load_k(row0, rows(p));
        load_v(row0, rows(p));
    }

    // q and this page's p (read 4 rows at a time) during the loop, the warps' O after it
    __shared__ __align__(16) union {
        struct {
            float q[G][D];
            float p[WARPS][G][PAGE];
        } loop;
        float o[WARPS][G][D];
    } sm;
    auto& q_s = sm.loop.q;
    auto& p_s = sm.loop.p;
    for (int i = threadIdx.x; i < G * D; i += THREADS)
        q_s[i / D][i % D] = __half2float(q[((size_t)b * nqh + qh0) * D + i]) * scale;
    __syncthreads();

    float m[G], l[G], o[G][VEC];
#pragma unroll
    for (int h = 0; h < G; h++) {
        m[h] = -FLT_MAX;
        l[h] = 0.0f;
#pragma unroll
        for (int e = 0; e < VEC; e++) o[h][e] = 0.0f;
    }

    for (; p < p1; p += WARPS) {
        const int n = rows(p);
        const bool valid = lane < n;
        const int pn = p + WARPS;
        const bool more = pn < p1;
        const size_t row_n = more ? base(pn) : 0;
        const int n_n = more ? rows(pn) : 0;

        float s[G] = {};
#pragma unroll
        for (int c = 0; c < KC; c++) {
            const unsigned* w = reinterpret_cast<const unsigned*>(&kr[c]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float kf[PER_WORD];
                E::cvt(w[i], kf);
#pragma unroll
                for (int e = 0; e < PER_WORD; e++) {
                    const int d = (c * 4 + i) * PER_WORD + e;
#pragma unroll
                    for (int h = 0; h < G; h++) s[h] = fmaf(q_s[h][d], kf[e], s[h]);
                }
            }
        }
        if constexpr (QUANT) {
#pragma unroll
            for (int h = 0; h < G; h++) s[h] *= ks;
        }
        if (more) load_k(row_n, n_n);

        float pr[G];
#pragma unroll
        for (int h = 0; h < G; h++) {
            const float m_new = fmaxf(m[h], warp_max(valid ? s[h] : -FLT_MAX));
            const float alpha = __expf(m[h] - m_new);
            pr[h] = valid ? __expf(s[h] - m_new) : 0.0f;
            l[h] = l[h] * alpha + warp_sum(pr[h]);
#pragma unroll
            for (int e = 0; e < VEC; e++) o[h][e] *= alpha;
            m[h] = m_new;
            if constexpr (QUANT) pr[h] *= vs;
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < G; h++) p_s[warp][h][lane] = pr[h];
        __syncwarp();

#pragma unroll
        for (int j0 = 0; j0 < PAGE; j0 += 4) {
            float v[4][VEC];
#pragma unroll
            for (int jj = 0; jj < 4; jj++)
#pragma unroll
                for (int i = 0; i < VEC / PER_WORD + (VEC < PER_WORD); i++) {
                    float f[PER_WORD];
                    E::cvt(VR::word(vr[j0 + jj], i), f);
#pragma unroll
                    for (int e = 0; e < PER_WORD && i * PER_WORD + e < VEC; e++) v[jj][i * PER_WORD + e] = f[e];
                }
#pragma unroll
            for (int h = 0; h < G; h++) {
                const float4 p4 = *reinterpret_cast<const float4*>(&p_s[warp][h][j0]);
#pragma unroll
                for (int e = 0; e < VEC; e++)
                    o[h][e] = fmaf(p4.w, v[3][e], fmaf(p4.z, v[2][e], fmaf(p4.y, v[1][e], fmaf(p4.x, v[0][e], o[h][e]))));
            }
        }
        if (more) load_v(row_n, n_n);
    }

    // Merge the warps: block max, then each warp's state rescaled to it
    __shared__ float m_s[WARPS][G], l_s[WARPS][G];
    auto& o_s = sm.o;
    __syncthreads();   // every warp is done with q_s
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < G; h++) m_s[warp][h] = m[h], l_s[warp][h] = l[h];
#pragma unroll
    for (int h = 0; h < G; h++)
#pragma unroll
        for (int e = 0; e < VEC; e++) o_s[warp][h][lane * VEC + e] = o[h][e];
    __syncthreads();

    for (int i = threadIdx.x; i < G * D; i += THREADS) {
        const int h = i / D, d = i % D;
        float M = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < WARPS; w++) M = fmaxf(M, m_s[w][h]);
        float L = 0.0f, O = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; w++) {
            const float a = __expf(m_s[w][h] - M);
            L += l_s[w][h] * a;
            O += o_s[w][h][d] * a;
        }
        const size_t row = ((size_t)b * nqh + qh0 + h) * nsplit + split;
        o_part[row * D + d] = O;
        if (d == 0) ml_part[row * 2] = M, ml_part[row * 2 + 1] = L;
    }
}

template <int D>
__global__ void merge_kernel(half* __restrict__ out, const float* __restrict__ o_part,
                             const float* __restrict__ ml_part, int nsplit) {
    const int qh = blockIdx.x, nqh = gridDim.x, b = blockIdx.y, d = threadIdx.x;
    const size_t row0 = ((size_t)b * nqh + qh) * nsplit;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, ml_part[(row0 + s) * 2]);
    float L = 0.0f, O = 0.0f;
    for (int s = 0; s < nsplit; s++) {
        const float a = __expf(ml_part[(row0 + s) * 2] - M);
        L += ml_part[(row0 + s) * 2 + 1] * a;
        O += o_part[(row0 + s) * D + d] * a;
    }
    out[((size_t)b * nqh + qh) * D + d] = __float2half(O / L);
}

// One warp per (token, head, K or V). Division is __fdiv_rn so --use_fast_math doesn't
// make it approximate: the bytes must match the PyTorch reference exactly.
template <int D>
__global__ void append_kernel(PagedKV kv, const half* __restrict__ k_new, const half* __restrict__ v_new,
                              const int* __restrict__ seq, const int* __restrict__ pos, int n) {
    constexpr int VEC = D / 32;
    const int item = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (item >= n * kv.kv_heads * 2) return;
    const int t = item / (kv.kv_heads * 2), h = item / 2 % kv.kv_heads, is_v = item % 2;
    const half* src = (is_v ? v_new : k_new) + ((size_t)t * kv.kv_heads + h) * D + lane * VEC;
    const int ps = pos[t];
    const size_t row = ((size_t)kv.pages[seq[t] * kv.page_stride + ps / PAGE] * kv.kv_heads + h) * PAGE + ps % PAGE;

    float x[VEC];
#pragma unroll
    for (int e = 0; e < VEC; e++) x[e] = __half2float(src[e]);
    if (kv.type == KvType::FP16) {
        half* dst = static_cast<half*>(is_v ? kv.v : kv.k) + row * D + lane * VEC;
#pragma unroll
        for (int e = 0; e < VEC; e++) dst[e] = src[e];
        return;
    }
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < VEC; e++) amax = fmaxf(amax, fabsf(x[e]));
    amax = warp_max(amax);
    const bool int8 = kv.type == KvType::INT8;
    const float qmax = int8 ? 127.0f : 448.0f;
    const float s = __fdiv_rn(amax, qmax);
    unsigned char* dst = static_cast<unsigned char*>(is_v ? kv.v : kv.k) + row * D + lane * VEC;
#pragma unroll
    for (int e = 0; e < VEC; e++) {
        const float y = s > 0.0f ? fminf(fmaxf(__fdiv_rn(x[e], s), -qmax), qmax) : 0.0f;
        dst[e] = int8 ? (unsigned char)(signed char)rintf(y) : __nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
    }
    if (lane == 0) (is_v ? kv.v_scale : kv.k_scale)[row] = s;
}

// Splits so the grid has ~8 blocks per SM; each warp of a block gets at least one page
void plan(int batch, int kv_heads, int max_len, int& nsplit, int& pages_per_split) {
    static int sms = 0;
    if (!sms) CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int npages = (max_len + PAGE - 1) / PAGE;
    const int want = (8 * sms + batch * kv_heads - 1) / (batch * kv_heads);
    pages_per_split = max(WARPS, (npages + want - 1) / want);
    nsplit = (npages + pages_per_split - 1) / pages_per_split;
}

float* g_o_part = nullptr;
float* g_ml_part = nullptr;
size_t g_part_rows = 0;

template <int D, int G, class E>
void launch(half* out, const half* q, const PagedKV& kv, int batch, int nsplit, int pps, float scale) {
    const dim3 grid(kv.kv_heads, nsplit, batch), mgrid(kv.kv_heads * G, batch);
    split_kernel<D, G, E><<<grid, THREADS>>>(q, static_cast<const char*>(kv.k), static_cast<const char*>(kv.v),
                                             kv.k_scale, kv.v_scale, kv.pages, kv.page_stride, kv.lens,
                                             kv.kv_heads, pps, scale, g_o_part, g_ml_part);
    merge_kernel<D><<<mgrid, D>>>(out, g_o_part, g_ml_part, nsplit);
}

template <int D, int G>
void launch(half* out, const half* q, const PagedKV& kv, int batch, int nsplit, int pps, float scale) {
    switch (kv.type) {
    case KvType::FP16: launch<D, G, F16>(out, q, kv, batch, nsplit, pps, scale); break;
    case KvType::INT8: launch<D, G, I8>(out, q, kv, batch, nsplit, pps, scale); break;
    case KvType::FP8: launch<D, G, F8>(out, q, kv, batch, nsplit, pps, scale); break;
    }
}

template <int D>
void launch(half* out, const half* q, const PagedKV& kv, int batch, int nsplit, int pps, float scale) {
    switch (kv.gqa) {
    case 4: launch<D, 4>(out, q, kv, batch, nsplit, pps, scale); break;
    case 8: launch<D, 8>(out, q, kv, batch, nsplit, pps, scale); break;
    case 16: launch<D, 16>(out, q, kv, batch, nsplit, pps, scale); break;
    default: fprintf(stderr, "gqa must be 4, 8 or 16\n"); exit(1);
    }
}

void check_dim(int d) {
    if (d != 64 && d != 128) {
        fprintf(stderr, "head_dim must be 64 or 128\n");
        exit(1);
    }
}

}  // namespace

int decode_attn_splits(int batch, int kv_heads, int max_len) {
    int nsplit, pps;
    plan(batch, kv_heads, max_len, nsplit, pps);
    return nsplit;
}

void decode_attn(half* out, const half* q, const PagedKV& kv, int batch, int max_len, float scale) {
    check_dim(kv.head_dim);
    int nsplit, pps;
    plan(batch, kv.kv_heads, max_len, nsplit, pps);
    const size_t rows = (size_t)batch * kv.kv_heads * kv.gqa * nsplit;
    if (rows > g_part_rows) {
        cudaFree(g_o_part);
        cudaFree(g_ml_part);
        CK(cudaMalloc(&g_o_part, rows * 128 * sizeof(float)));
        CK(cudaMalloc(&g_ml_part, rows * 2 * sizeof(float)));
        g_part_rows = rows;
    }
    if (kv.head_dim == 64) launch<64>(out, q, kv, batch, nsplit, pps, scale);
    else launch<128>(out, q, kv, batch, nsplit, pps, scale);
}

void append_kv(const PagedKV& kv, const half* k_new, const half* v_new, const int* seq, const int* pos, int n) {
    check_dim(kv.head_dim);
    const int blocks = (n * kv.kv_heads * 2 + WARPS - 1) / WARPS;
    if (kv.head_dim == 64) append_kernel<64><<<blocks, THREADS>>>(kv, k_new, v_new, seq, pos, n);
    else append_kernel<128><<<blocks, THREADS>>>(kv, k_new, v_new, seq, pos, n);
}
