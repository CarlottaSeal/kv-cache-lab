#pragma once

#include <cuda_fp16.h>

// Paged KV cache: the K and V pools are [pages, kv_heads, PAGE, head_dim]. Sequence b's
// position p is in page pages[b * page_stride + p / PAGE], row p % PAGE.
constexpr int PAGE = 32;

// INT8 and FP8 (E4M3) store one FP32 scale per token per head, [pages, kv_heads, PAGE]:
// x ≈ q · scale with scale = amax / 127 (INT8) or amax / 448 (FP8), round to nearest even.
enum class KvType { FP16, INT8, FP8 };

inline int kv_elem_bytes(KvType t) { return t == KvType::FP16 ? 2 : 1; }
inline const char* kv_name(KvType t) { return t == KvType::FP16 ? "fp16" : t == KvType::INT8 ? "int8" : "fp8"; }

struct PagedKV {
    void* k;
    void* v;
    float* k_scale;      // quantized types only
    float* v_scale;
    const int* pages;    // [batch, page_stride]
    int page_stride;
    const int* lens;     // [batch] context length of each sequence
    int kv_heads;
    int head_dim;        // 64 or 128
    KvType type;
    int gqa = 4;         // Q heads per KV head: 4, 8 or 16
};

// Decode attention, one query token per sequence: q [batch, kv_heads·gqa, head_dim] FP16,
// out the same shape. max_len bounds lens[] and sizes the grid. scale multiplies q·k.
// tensor_cores: S and P·V as mma.sync with the Q heads of a KV head as M; false runs the
// CUDA-core kernel (FMAs), kept for comparison.
void decode_attn(half* out, const half* q, const PagedKV& kv, int batch, int max_len, float scale,
                 bool tensor_cores = true);

// The split count the launcher picks for this shape (for reports)
int decode_attn_splits(int batch, int kv_heads, int max_len);

// Writes n new tokens into the cache, quantizing for INT8/FP8: k_new, v_new [n, kv_heads, head_dim];
// token i goes to sequence seq[i] at position pos[i] (its page must already be in the table).
void append_kv(const PagedKV& kv, const half* k_new, const half* v_new, const int* seq, const int* pos, int n);
