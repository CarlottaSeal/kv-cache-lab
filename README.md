# kv-cache-lab

How much faster does decode attention get when the KV cache is INT8 or FP8 instead of FP16,
and what does it cost in accuracy? This repo has a paged split-KV decode attention kernel for
the three formats, a quantizing append, a benchmark across batch, context length and GQA ratio,
and accuracy measured on real K/V from Llama 3.2 1B.

Scope: one attention layer. Speed numbers are for that kernel alone, not a whole model.
Accuracy is fake-quant in PyTorch (K/V are quantized and dequantized inside HF's attention),
not the CUDA kernel running a model.

Hardware: RTX 5070 Ti (sm_120, 70 SMs, 48 MB L2, 16 GB), CUDA 13.2, Windows.

## Build and run

```
cmake -S . -B build -DCUDA_ARCH=120
cmake --build build --config Release
build/Release/read_bw              # sequential-read ceiling
build/Release/test_attn            # kernel vs CPU reference, all formats
build/Release/bench_attn [--contig] [--gqa N] [D B L]
build/Release/quant_dump data/quant_64.bin 64
python scripts/check_quant.py data/quant_64.bin      # append bytes vs PyTorch
python scripts/kv_stats.py                           # real K/V statistics, attention error
python scripts/ppl.py                                # fake-quant perplexity
```

The Python scripts want torch with sm_120 support, transformers, the Llama 3.2 1B weights
(path in `scripts/kvq.py`) and three Project Gutenberg books in `data/text/` (1342, 2701, 98).

## Layout and kernel

The cache is a pool of 32-token pages, `[pages, kv_heads, 32, head_dim]`, with a page table per
sequence. A page of one head is contiguous: 4 KB of K at head_dim 64 in FP16, 2 KB in INT8/FP8.

INT8 and FP8 (E4M3) keep one FP32 scale per token per head: `scale = amax / 127` or `amax / 448`,
values rounded to nearest even. A token is quantized when it is appended (one warp per token,
head and K/V), so decode never re-quantizes anything.

Decode attention is split-KV. A block owns one KV head, the Q heads that share it, and a run of
pages; each of its 4 warps takes one page at a time, and a second kernel merges the splits.
Inside a page, lane j computes the score of row j for every Q head, so K's scale multiplies the
score once. V's scale is folded into p before P·V. Dequantization is the int8/fp8 to float
conversion and nothing else.

Two things got the FP16 kernel to the bandwidth ceiling:

- **Keep many loads in flight per warp.** The first version read V one row group at a time
  after the softmax, about five dependent DRAM round trips per page. Now the whole page of K and
  V sits in registers, and the next page's K is issued as soon as the scores are done, its V as
  soon as P·V is done. B = 1, 16K, head_dim 128 went from 60% to 72% of the ceiling, 128K from
  88% to 92%.
- **Enough blocks.** About 8 blocks per SM; fewer left B = 1 and B = 4 short of warps.

## Bandwidth ceiling

A grid-stride `uint4` read kernel peaks at 829 GB/s (2 GB buffer); 32 MB reads at 743 GB/s,
64 MB at 778. The benchmark flushes L2 with a 96 MB write before every timed launch and reports
the median of 20. Percentages below are of 829 GB/s, counting the K/V bytes read (scales
included).

## FP16 baseline

8 KV heads, 4 Q heads per KV head, pages in shuffled order:

| head_dim | B | L | µs | % of 829 GB/s |
|---|---|---|---|---|
| 64 | 1 | 16K | 61.6 | 66% |
| 64 | 1 | 128K | 365 | 89% |
| 64 | 16 | 16K | 709 | 91% |
| 64 | 64 | 16K | 2692 | 96% |
| 128 | 1 | 16K | 113 | 72% |
| 128 | 1 | 128K | 703 | 92% |
| 128 | 4 | 128K | 2672 | 97% |
| 128 | 16 | 32K | 2701 | 96% |

Pages in order instead of shuffled make no difference. B = 1 below 32K stays under 80% (16K is
a 33 MB read at head_dim 64, where plain reads reach only 743 GB/s; the merge launch and the
block ramp take a fixed few µs). The largest case, 4 GB of cache, drops to 88–91% in-order and
shuffled alike; I didn't look into it.

## INT8 and FP8: speed

With a 4-byte scale per token per head, a 1-byte cache moves `2D / (D + 4)` times fewer bytes:
1.88× at head_dim 64, 1.94× at 128. At GQA 4 the kernel gets close to that once the shape is
bandwidth-bound (full table in `results/bench_gqa4.txt`):

| head_dim | B | L | FP16 µs | INT8 µs | INT8 × | FP8 × |
|---|---|---|---|---|---|---|
| 64 | 1 | 1K | 10.4 | 8.4 | 1.24 | 1.24 |
| 64 | 1 | 16K | 61.6 | 35.0 | 1.76 | 1.76 |
| 64 | 1 | 128K | 365 | 199 | 1.84 | 1.84 |
| 64 | 64 | 16K | 2692 | 1432 | 1.88 | 1.89 |
| 128 | 1 | 4K | 39.1 | 24.9 | 1.57 | 1.58 |
| 128 | 4 | 128K | 2672 | 1434 | 1.86 | 1.83 |
| 128 | 64 | 16K | 5625 | 2788 | 2.02 | 2.01 |

Short contexts gain less because the launch is mostly fixed cost. The 2.02× at 128 / 64 / 16K is
above the byte limit only because FP16 is at 92% there and INT8 at 96%.

The append (quantize and scatter into the page) matches a PyTorch reference bit for bit, bytes
and scales, on rows that include zeros, FP16 subnormals, outlier channels, values that sit
exactly on INT8 and FP8 rounding ties, and FP8 subnormals. Division in the kernel is
`__fdiv_rn`: with `--use_fast_math` a plain `/` is approximate and the bytes stop matching.

## When dequantization isn't the problem, and what is

The question going in was whether converting int8/fp8 to float would make the kernel compute
bound. At GQA 4 it doesn't come close: under ncu at head_dim 64, B = 64, 16K, the INT8 kernel
executes 320 M warp instructions against FP16's 295 M (+8% for half the bytes), DRAM is at 94% of
peak, and the SMs issue in 29% of cycles.

What does change the picture is the number of Q heads per KV head. Every K and V element costs
one FMA per Q head in the scores and one in P·V, so a 1-byte cache with GQA G does 4G FLOPs per
byte. Against ~44 TFLOPS of FP32 and 829 GB/s, the ridge is ~53 FLOPs/byte: GQA 16 with a 1-byte
cache (64 FLOPs/byte) is past it before counting any conversion, shared-memory or shuffle
instructions.

| head_dim 64, B = 64, 16K | FP16 µs | INT8 µs | INT8 × |
|---|---|---|---|
| GQA 4 (Llama 3 8B) | 2692 | 1432 | 1.88 |
| GQA 8 (Llama 3 70B) | 2713 | 1434 | 1.89 |
| GQA 16 (Llama 3 405B) | 2813 | 2424 | 1.16 |

At head_dim 64 and GQA 16, every shape from B = 1 to 64 sits at 1.1–1.25×. ncu at B = 64, 16K: 897 M warp
instructions, FMA pipe 37%, LSU pipe 70%, issue in 50% of cycles with only 16% of warp slots
occupied (193 registers per thread).

The LSU pipe was at 95% before one change: P·V used to broadcast each p with `__shfl_sync`, one
shuffle per row per Q head. Now each warp writes its page's p to shared memory once and P·V reads
four rows at a time as a `float4`. That took GQA 16 FP16 at head_dim 128 from ~52% to ~77% of the
ceiling and moved INT8 at head_dim 64 from ~49% to ~57%, but the CUDA-core design is still out
of issue slots at GQA 16. The way past it would be tensor cores: 16 Q heads fill the M = 16 of an
`mma.m16n8k16`. Not done here.

## Accuracy on real K/V

Llama 3.2 1B in FP16 (16 layers, 8 KV heads, head_dim 64), book text. Five schemes:

- **int8 / fp8**: what the kernel does, per token per head.
- **int4**: asymmetric min/max per token per head.
- **kivi4**: K asymmetric per channel over 32-token groups, V as int4. Real KIVI keeps the most
  recent tokens in FP16 for every query; a single prefill pass can't model that, so this is
  somewhat pessimistic for KIVI.

The per-token schemes quantize each token by itself, so applying them to a whole prefill gives
exactly what decode would see.

**Outliers.** On a 32K window of Moby Dick, averaged over layers, K's largest per-channel RMS is
6.0× the median channel (7.2× before RoPE, which rotates channel pairs and spreads outliers
into partners); V's is 2.7×. Within a token's head vector, amax / RMS averages 4.1 for K and 3.1
for V. Per-layer numbers are in `results/kv_stats.txt`.

**Attention output error**, last 256 queries of the 32K window, FP32 reference, mean over layers:
INT8 2.4%, FP8 7.6%, KIVI-style INT4 13%, per-token INT4 32%.

**Perplexity.** Three books, 96K tokens each, cut into windows of each length:

| context | FP16 | INT8 | FP8 | INT4 | KIVI4 |
|---|---|---|---|---|---|
| 4K | 15.025 | 15.064 | 15.222 | 18.424 | 15.319 |
| 16K | 14.260 | 14.297 | 14.461 | 17.710 | 14.551 |
| 32K | 14.015 | 14.056 | 14.227 | 17.494 | 14.307 |

INT8 costs +0.3%, FP8 +1.4%, KIVI-style INT4 +2%, per-token INT4 +23–25%. The costs barely move
from 4K to 32K.

Quantizing only one of K and V shows where it comes from (4K / 32K):

| | FP8 K only | FP8 V only | INT4 K only | INT4 V only | INT4 K per channel |
|---|---|---|---|---|---|
| 4K | 15.219 | 15.029 | 18.272 | 15.142 | 15.202 |
| 32K | 14.223 | 14.019 | 17.333 | 14.122 | 14.201 |

Nearly all of FP8's cost and of per-token INT4's cost is K. K's error goes through the softmax
exponent and K has the outlier channels: a per-token scale has to cover the outlier, leaving
coarse steps for the other 63 channels. Grouping K per channel instead cuts INT4 K's cost from
+3.2 to +0.2. V errors get averaged by P·V.

FP8 is worse than INT8 here because the scale is already per token per head. E4M3's wide
exponent range buys nothing at that granularity, and it keeps only 3 mantissa bits against
INT8's ~7. FP8 makes more sense with a coarse scale (per tensor or per head), which this repo
doesn't test.

## When KV quantization is worth it

- **The attention kernel**: 1.8–2.0× at GQA 4 (1.6–1.9× at GQA 8) once the read is big enough to be
  bandwidth-bound (roughly B·L ≥ 16K tokens at head_dim 64); 1.2–1.6× at short single contexts;
  little at GQA 16 on CUDA cores.
- **A whole decode step**: attention is only part of the step. In
  [llama-cuda-inference](https://github.com/CarlottaSeal/llama-cuda-inference) (the same 1B
  model, FP16), decode attention at ~1900 cached tokens was ~5% of a step and ran at ~300 GB/s,
  so quantizing the cache there wasn't worth it. By bytes, every decode step reads the FP16
  weights (2.36 GB) once, and each cached token adds 32 KB of K/V (16 layers × 8 heads × 64 × 2 × FP16);
  the cache becomes the larger read only past ~72K cached tokens across the batch. That's
  arithmetic, not a measurement.
- **Accuracy**: INT8 per token is close to free (+0.3% perplexity). FP8 per token costs ~5× more
  than INT8 for the same bytes. Going to 4 bits needs K grouped per channel.

## Limitations

- Single layer; no end-to-end speedup claims. Accuracy is fake-quant in PyTorch.
- Scales are FP32; FP16 scales would raise the byte limit from 1.88× to 1.94× at head_dim 64.
- No tensor-core path, so GQA 16 is issue-bound.
- B = 1 below 32K doesn't reach 80% of the read ceiling.
- No INT4 kernel; INT4 results are accuracy only.
- Under ncu, use `--clock-control none`; with locked clocks one INT8 run timed at 2–3 ms
  against 1.4 ms unlocked.

## Files

```
include/attn.cuh          cache layout, formats, API
src/attn.cu               split kernel, merge kernel, append
bench/read_bw.cu          sequential-read ceiling
bench/bench_attn.cu       format × B × L × GQA sweep
tests/test_attn.cu        kernel vs CPU reference on the dequantized cache
tests/quant_dump.cu       append output for the bit-exact check
scripts/check_quant.py    PyTorch reference for the append
scripts/kvq.py            fake-quant schemes, attention hook
scripts/kv_stats.py       K/V statistics and attention error on real K/V
scripts/ppl.py            fake-quant perplexity
results/                  the numbers quoted here
```
