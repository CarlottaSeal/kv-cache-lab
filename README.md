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
build/Release/bench_attn [--contig] [--gqa N] [--simt] [D B L]
build/Release/quant_dump data/quant_64.bin 64
python scripts/check_quant.py data/quant_64.bin      # append bytes vs PyTorch
python scripts/kv_stats.py                           # real K/V statistics, attention error
python scripts/ppl.py                                # fake-quant perplexity
```

The Python scripts want torch with sm_120 support, transformers, the Llama 3.2 1B weights
(path in `scripts/kvq.py`) and three Project Gutenberg books in `data/text/` (1342, 2701, 98).

## Layout and kernels

The cache is a pool of 32-token pages, `[pages, kv_heads, 32, head_dim]`, with a page table per
sequence. A page of one head is contiguous: 4 KB of K at head_dim 64 in FP16, 2 KB in INT8/FP8.

INT8 and FP8 (E4M3) keep one FP32 scale per token per head: `scale = amax / 127` or `amax / 448`,
values rounded to nearest even. A token is quantized when it is appended (one warp per token,
head and K/V), so decode never re-quantizes anything.

Decode attention is split-KV. A block owns one KV head, the Q heads that share it, and a run of
pages; each of its 4 warps takes one page at a time, and a second kernel merges the splits.
There are two versions of the block's inner loop:

- **CUDA cores** (`split_kernel`, `--simt` in the benchmark). Lane j computes the score of K row
  j for every Q head with FMAs, so K's scale multiplies the score once; V's scale is folded into
  p, which goes through shared memory and is read four rows at a time in P·V.
- **Tensor cores** (`tc_kernel`, the default). S = Q·Kᵀ and O += P·V are `mma.m16n8k16`, with the
  Q heads of the KV head as the 16 rows (zero rows when there are fewer). Lane (g, t) loads
  16-byte runs of K row g of each 8-token tile straight into registers; the dims inside the dot
  product are permuted so those bytes already are the B fragment, and Q's A fragments are built
  once in the same order. V works the same way: each lane loads the rows of the 8 tokens whose p
  it holds, a contiguous run of D/8 dims each, and the output dims are un-permuted when the warp
  writes its result. No shared memory until the merge. INT8 goes to FP16 exactly with a
  byte-permute and a magic-number subtract, FP8 with the hardware fp8x2 conversion. K's scale
  multiplies S in FP32; V's multiplies the V fragment in FP16 (folding it into p, as the
  CUDA-core kernel does, would push small p·scale values into FP16 subnormals).

Two things got the first kernel to the bandwidth ceiling, and the tensor-core one keeps both:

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
included). The largest attention reads land at 99–100%: the read kernel is a good target, not an
exact limit.

## FP16

8 KV heads, 4 Q heads per KV head, pages in shuffled order, % of 829 GB/s:

| head_dim | B | L | tensor cores µs | tensor cores | CUDA cores |
|---|---|---|---|---|---|
| 64 | 1 | 16K | 57.3 | 71% | 66% |
| 64 | 1 | 128K | 353 | 92% | 89% |
| 64 | 16 | 16K | 676 | 96% | 92% |
| 64 | 64 | 16K | 2600 | 100% | 96% |
| 128 | 1 | 16K | 109 | 74% | 72% |
| 128 | 1 | 128K | 690 | 94% | 92% |
| 128 | 4 | 128K | 2619 | 99% | 97% |
| 128 | 16 | 32K | 2607 | 99% | 96% |

Pages in order instead of shuffled make no difference. B = 1 at 16K stays under 80% (a 33 MB
read at head_dim 64, where plain reads reach only 743 GB/s; the merge launch and the block ramp
take a fixed few µs). With the CUDA-core kernel the largest case, 4 GB of cache, dropped to
88–91% in order and shuffled alike; I didn't look into it.

## INT8 and FP8: speed

With a 4-byte scale per token per head, a 1-byte cache moves `2D / (D + 4)` times fewer bytes:
1.88× at head_dim 64, 1.94× at 128. Once the shape is bandwidth-bound the kernel gets close to
that (GQA 4, tensor cores; full tables in `results/`):

| head_dim | B | L | FP16 µs | INT8 µs | INT8 × | FP8 × |
|---|---|---|---|---|---|---|
| 64 | 1 | 1K | 10.4 | 8.4 | 1.24 | 1.24 |
| 64 | 1 | 16K | 57.3 | 35.0 | 1.64 | 1.56 |
| 64 | 1 | 128K | 353 | 199 | 1.78 | 1.78 |
| 64 | 64 | 16K | 2600 | 1419 | 1.83 | 1.83 |
| 128 | 1 | 4K | 37.1 | 24.7 | 1.50 | 1.51 |
| 128 | 4 | 128K | 2619 | 1389 | 1.89 | 1.89 |
| 128 | 64 | 16K | 5172 | 2723 | 1.90 | 1.89 |

Short contexts gain less because the launch is mostly fixed cost. At GQA 4 the CUDA-core kernel
is within about 10% of these numbers (`results/bench_gqa4_simt.txt`).

The append (quantize and scatter into the page) matches a PyTorch reference bit for bit, bytes
and scales, on rows that include zeros, FP16 subnormals, outlier channels, values that sit
exactly on INT8 and FP8 rounding ties, and FP8 subnormals. Division in the kernel is
`__fdiv_rn`: with `--use_fast_math` a plain `/` is approximate and the bytes stop matching.

## Dequantization isn't the problem; FLOPs per byte are

The question going in was whether converting int8/fp8 to float would make the kernel compute
bound. At GQA 4 it doesn't come close: under ncu at head_dim 64, B = 64, 16K, the CUDA-core
INT8 kernel executes 320 M warp instructions against FP16's 295 M (+8% for half the bytes), DRAM
is at 94% of peak, and the SMs issue in 29% of cycles.

What does change the picture is the number of Q heads per KV head. Every K and V element costs
one FMA per Q head in the scores and one in P·V, so a 1-byte cache with GQA G does 4G FLOPs per
byte. Against ~44 TFLOPS of FP32 and 829 GB/s, the ridge is ~53 FLOPs/byte: GQA 16 with a 1-byte
cache (64 FLOPs/byte) is past it before counting any conversion, shared-memory or shuffle
instructions. Measured at B = 64, 16K:

| | head_dim 64, CUDA cores | head_dim 64, tensor cores | head_dim 128, CUDA cores | head_dim 128, tensor cores |
|---|---|---|---|---|
| GQA 4 (as Llama 3 8B), INT8 × | 1.87 | 1.83 | 1.90 | 1.90 |
| GQA 8 (as Llama 3 70B), INT8 × | 1.87 | 1.83 | 1.85 | 1.92 |
| GQA 16 (as Llama 3 405B), INT8 × | 1.16 | 1.82 | 1.89 | 1.93 |
| GQA 16, FP16 % of ceiling | 93% | 99% | 80% | 98% |

On CUDA cores, at head_dim 64 and GQA 16, every shape from B = 1 to 64 sat at 1.1–1.25×. ncu at
B = 64, 16K: 897 M warp instructions, FMA pipe 37%, LSU pipe 70%, issue in 50% of cycles with
only 16% of warp slots occupied (193 registers per thread). The LSU pipe had been at 95% before
P·V stopped broadcasting p with one `__shfl_sync` per row per Q head; that change lifted GQA 16
FP16 at head_dim 128 from ~52% to ~77%, but left the kernel out of issue slots.

The tensor-core kernel moves the per-Q-head work onto the MMA. What stays on the CUDA cores, the
conversion and the V scale, costs the same per byte whatever the GQA ratio. Same shape, INT8:
145 M warp instructions instead of 897 M, issue in 13% of cycles, tensor pipe 26%, DRAM 94%, and
1.82× over FP16 instead of 1.16×. Across the GQA 16 sweep the tensor-core kernel is 1.3–1.8×
faster than the CUDA-core one for INT8; at GQA 4 the two are within about 10%, the
tensor-core one ahead in most shapes.

Precision: P, q·scale and V·scale are rounded to FP16 for the MMA. Against the CPU reference the
worst error in the tests is 6.8e-4 (peak 1.0) for the tensor-core kernel and 2.4e-4 for the
CUDA-core one, both far inside the error quantization itself adds.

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

- **The attention kernel**: 1.7–1.9× at GQA 4, 8 and 16 with the tensor-core kernel once the read
  is big enough to be bandwidth-bound (roughly B·L ≥ 16K tokens); 1.0–1.5× at short single
  contexts. On CUDA cores GQA 16 gets little at head_dim 64 (1.16×) because it's issue-bound.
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
- The tensor-core kernel at FP16 head_dim 128 uses 255 registers and spills a little to stack.
- B = 1 below 32K doesn't reach 80% of the read ceiling.
- No INT4 kernel; INT4 results are accuracy only.
- Under ncu, use `--clock-control none`; with locked clocks one INT8 run timed at 2–3 ms
  against 1.4 ms unlocked.

## Files

```
include/attn.cuh          cache layout, formats, API
src/attn.cu               CUDA-core and tensor-core decode kernels, merge, append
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
