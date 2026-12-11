// Paged split-KV decode attention, FP16 K/V.
//
// split kernel, grid (kv_head, split, batch), 4 warps: the block owns one KV head, its GQA
// Q heads, and a run of pages; each warp takes one page (32 positions) at a time.
//   scores  lane j: K row j of the page · q for the 4 heads (q·scale in smem)
//   softmax per-head running (m, l) per warp, warp max/sum by shuffles
//   P·V     lane owns head_dim/32 dims, reads one V row per position, p by shuffle
// The 4 warps are merged in smem; the block writes its (m, l, unnormalized O).
// merge kernel, grid (q_head, batch): rescales and sums the splits in order.

#include "attn.cuh"
#include "bench.cuh"
#include <cfloat>
#include <type_traits>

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

template <int D>
__global__ void __launch_bounds__(THREADS)
split_kernel(const half* __restrict__ q, const half* __restrict__ kpool, const half* __restrict__ vpool,
             const int* __restrict__ pages, int page_stride, const int* __restrict__ lens, int kv_heads,
             int pages_per_split, float scale, float* __restrict__ o_part, float* __restrict__ ml_part) {
    constexpr int VEC = D / 32;   // dims per lane in P·V
    const int kvh = blockIdx.x, split = blockIdx.y, nsplit = gridDim.y, b = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nqh = kv_heads * GQA, qh0 = kvh * GQA;
    const int len = lens[b];
    const int p0 = split * pages_per_split;
    const int p1 = min((len + PAGE - 1) / PAGE, p0 + pages_per_split);

    // K/V of a page live in registers: lane j holds K row j, and its VEC dims of every V row.
    // The next page's K is issued once the scores are done, its V once P·V is done.
    using VRaw = std::conditional_t<VEC == 2, unsigned, uint2>;
    uint4 kr[D / 8];
    VRaw vr[PAGE];
    auto rows = [&](int p) { return min(PAGE, len - p * PAGE); };
    auto base = [&](int p) { return ((size_t)pages[b * page_stride + p] * kv_heads + kvh) * PAGE * D; };
    auto load_k = [&](size_t blk, int n) {
        const uint4* src = reinterpret_cast<const uint4*>(kpool + blk + lane * D);
#pragma unroll
        for (int c = 0; c < D / 8; c++) kr[c] = lane < n ? __ldg(src + c) : uint4{};
    };
    auto load_v = [&](size_t blk, int n) {
        const VRaw* src = reinterpret_cast<const VRaw*>(vpool + blk + lane * VEC);
#pragma unroll
        for (int j = 0; j < PAGE; j++) vr[j] = j < n ? __ldg(src + j * (D / VEC)) : VRaw{};
    };

    int p = p0 + warp;
    if (p < p1) {
        const size_t blk = base(p);
        load_k(blk, rows(p));
        load_v(blk, rows(p));
    }

    __shared__ float q_s[GQA][D];
    for (int i = threadIdx.x; i < GQA * D; i += THREADS)
        q_s[i / D][i % D] = __half2float(q[((size_t)b * nqh + qh0) * D + i]) * scale;
    __syncthreads();

    float m[GQA], l[GQA], o[GQA][VEC];
#pragma unroll
    for (int h = 0; h < GQA; h++) {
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
        const size_t blk_n = more ? base(pn) : 0;
        const int n_n = more ? rows(pn) : 0;

        float s[GQA] = {};
#pragma unroll
        for (int c = 0; c < D / 8; c++) {
            const half2* k2 = reinterpret_cast<const half2*>(&kr[c]);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float2 kf = __half22float2(k2[e]);
                const int d = c * 8 + e * 2;
#pragma unroll
                for (int h = 0; h < GQA; h++) s[h] = fmaf(q_s[h][d], kf.x, fmaf(q_s[h][d + 1], kf.y, s[h]));
            }
        }
        if (more) load_k(blk_n, n_n);

        float pr[GQA];
#pragma unroll
        for (int h = 0; h < GQA; h++) {
            const float m_new = fmaxf(m[h], warp_max(valid ? s[h] : -FLT_MAX));
            const float alpha = __expf(m[h] - m_new);
            pr[h] = valid ? __expf(s[h] - m_new) : 0.0f;
            l[h] = l[h] * alpha + warp_sum(pr[h]);
#pragma unroll
            for (int e = 0; e < VEC; e++) o[h][e] *= alpha;
            m[h] = m_new;
        }

#pragma unroll
        for (int j = 0; j < PAGE; j++) {
            float v[VEC];
            if constexpr (VEC == 2) {
                float2 f = __half22float2(*reinterpret_cast<const half2*>(&vr[j]));
                v[0] = f.x; v[1] = f.y;
            } else {
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&vr[j].x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&vr[j].y));
                v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            }
#pragma unroll
            for (int h = 0; h < GQA; h++) {
                const float pj = __shfl_sync(0xffffffffu, pr[h], j);
#pragma unroll
                for (int e = 0; e < VEC; e++) o[h][e] = fmaf(pj, v[e], o[h][e]);
            }
        }
        if (more) load_v(blk_n, n_n);
    }

    // Merge the warps: block max, then each warp's state rescaled to it
    __shared__ float m_s[WARPS][GQA], l_s[WARPS][GQA];
    __shared__ float o_s[WARPS][GQA][D];
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < GQA; h++) m_s[warp][h] = m[h], l_s[warp][h] = l[h];
#pragma unroll
    for (int h = 0; h < GQA; h++)
#pragma unroll
        for (int e = 0; e < VEC; e++) o_s[warp][h][lane * VEC + e] = o[h][e];
    __syncthreads();

    for (int i = threadIdx.x; i < GQA * D; i += THREADS) {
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

}  // namespace

int decode_attn_splits(int batch, int kv_heads, int max_len) {
    int nsplit, pps;
    plan(batch, kv_heads, max_len, nsplit, pps);
    return nsplit;
}

void decode_attn_fp16(half* out, const half* q, const PagedKV& kv, int batch, int max_len, float scale) {
    int nsplit, pps;
    plan(batch, kv.kv_heads, max_len, nsplit, pps);
    const int nqh = kv.kv_heads * GQA;
    const size_t rows = (size_t)batch * nqh * nsplit;
    if (rows > g_part_rows) {
        cudaFree(g_o_part);
        cudaFree(g_ml_part);
        CK(cudaMalloc(&g_o_part, rows * 128 * sizeof(float)));
        CK(cudaMalloc(&g_ml_part, rows * 2 * sizeof(float)));
        g_part_rows = rows;
    }
    const dim3 grid(kv.kv_heads, nsplit, batch), mgrid(nqh, batch);
    const half* k = static_cast<const half*>(kv.k);
    const half* v = static_cast<const half*>(kv.v);
    if (kv.head_dim == 64) {
        split_kernel<64><<<grid, THREADS>>>(q, k, v, kv.pages, kv.page_stride, kv.lens, kv.kv_heads, pps, scale,
                                           g_o_part, g_ml_part);
        merge_kernel<64><<<mgrid, 64>>>(out, g_o_part, g_ml_part, nsplit);
    } else if (kv.head_dim == 128) {
        split_kernel<128><<<grid, THREADS>>>(q, k, v, kv.pages, kv.page_stride, kv.lens, kv.kv_heads, pps, scale,
                                            g_o_part, g_ml_part);
        merge_kernel<128><<<mgrid, 128>>>(out, g_o_part, g_ml_part, nsplit);
    } else {
        fprintf(stderr, "decode_attn_fp16: head_dim must be 64 or 128\n");
        exit(1);
    }
}
