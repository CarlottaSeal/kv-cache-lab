#pragma once

#include <cuda_fp16.h>

// Paged KV cache: the K and V pools are [pages, kv_heads, PAGE, head_dim]. Sequence b's
// position p is in page pages[b * page_stride + p / PAGE], row p % PAGE.
constexpr int PAGE = 32;
constexpr int GQA = 4;   // Q heads per KV head

struct PagedKV {
    const void* k;
    const void* v;
    const int* pages;    // [batch, page_stride]
    int page_stride;
    const int* lens;     // [batch] context length of each sequence
    int kv_heads;
    int head_dim;        // 64 or 128
};

// Decode attention, one query token per sequence: q [batch, kv_heads·GQA, head_dim] FP16,
// out the same shape. max_len bounds lens[] and sizes the grid. scale multiplies q·k.
void decode_attn_fp16(half* out, const half* q, const PagedKV& kv, int batch, int max_len, float scale);

// The split count the launcher picks for this shape (for reports)
int decode_attn_splits(int batch, int kv_heads, int max_len);
