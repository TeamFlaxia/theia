# WebGPU Q8 GEMM spike

Goal: is a WebGPU backend worth porting, and does Q8_0 stay quantized on the
device?

## Kernel

`webgpu/q8gemm.wgsl` keeps the GGUF layout: `wq` is the packed i8 quants
(4 per `u32`) and `ws` the f32 block scales. The shader dequantizes a 32-row x
32-column weight tile into workgroup memory once per 32-token tile, so each
weight is unpacked once and reused by every token. Activations stay f32 (no
`shader-f16`, which is missing on Pascal and ~80% of Linux devices), so
precision is _better_ than the production i16 path.

Tile: 256 threads, 32 rows x 32 tokens, 1024 shared f32 per operand with a
`+1` bank-conflict pad, f32 accumulate per thread over 4 rows.

## Measured (real `blk.0.ffn_*` tensor bytes)

| device                      | shape                      |  GMAC/s | vs wasm SIMD (19 GMAC/s) |
| --------------------------- | -------------------------- | ------: | -----------------------: |
| NVIDIA GTX 1080, Vulkan     | 3584x1024x32 (ffn gate/up) | **419** |                      22x |
| NVIDIA GTX 1080, Vulkan     | 1024x3584x32 (ffn down)    | **313** |                      16x |
| llvmpipe (software), Vulkan | 3584x1024x32               |     2.5 |                    0.13x |

Numerical check against an f64 CPU dot product: max relative error
**3.6e-6**. Peak was measured with 16-64 back-to-back dispatches per submit;
one dispatch per submit costs ~30% more (0.363 ms vs 0.280 ms), so the port
must batch dispatches rather than round-trip per layer.

Reported iGPU data for the same class of kernel is ~95 GMAC/s (Vega 7), i.e.
~5x wasm, so the browser win is 5-20x depending on the GPU.

## Constraints that shape the port

- `maxBufferSize` defaults to 256 MiB and `maxStorageBufferBindingSize` to
  128 MiB. The 814 MB of weights must be split into <=128 MiB bindings
  (7 buffers) and the 258 MiB LM head does not fit in one buffer; either
  `requiredLimits` is requested or the matrices are chunked.
- WebGPU submission is asynchronous, while the current `forward` is a
  synchronous Rust call stack. A hybrid "GPU matmul service" cannot block, so
  the forward loop has to become an async state machine (await between
  layers), or the whole model has to move behind a JS/GPU driver. This, not
  the kernel, is the bulk of the work.
- The wasm backend stays: WebGPU is ~87% of browsers and absent on older iOS.

## Verdict

Kernel feasibility is proven and comfortably clears the gate (>=80 GFLOPS on a
real adapter, exact-enough numerics). The port is justified, but it is an
async-restructure project rather than a kernel swap.

## Integration result

The forward pass is now async (`crates/friedflaxia-core/src/gpu.rs`): each Q8
projection is offered to the host backend and falls back to the wasm kernel
when the backend declines. Only the projection matmuls are offloaded; the logits
head (`matmul_range`), GDN recurrence, convolution, attention and top-k stay on
the CPU.

Measured in Chromium (Playwright, headful, `--ignore-gpu-blocklist
--enable-unsafe-webgpu --enable-features=Vulkan --use-vulkan=native`) on a real
NVIDIA adapter, same 814 MB Q8 artifact:

| stage               | wasm SIMD |      WebGPU |       |
| ------------------- | --------: | ----------: | ----- |
| forward             |   3023 ms | **1488 ms** | 2.03x |
| - FFN               |   1412 ms |  **535 ms** | 2.64x |
| - linear/GDN        |   1351 ms |  **804 ms** | 1.68x |
| - full attention    |    259 ms |  **149 ms** | 1.74x |
| logits (still wasm) |    565 ms |      556 ms | -     |
| single denoise step |   3660 ms | **2115 ms** | 1.73x |

Correctness: **76 positions, top-1 100%** against the wasm path; top-5
probabilities agree to ~1e-6. Weight chunking uploads 529 MB of the 814 MB
artifact (the LM head stays on the CPU) across 7 chunked bindings.

The remaining gap to the kernel rate is per-call launch plus readback latency:
192 GPU matmuls per forward, each ~0.3 ms of work. Batching the independent
projections of a layer into one submit is the next lever.

## Round-trip cost and the 100 tok/s ceiling

Measured in Chromium on a real NVIDIA adapter:

| experiment                                          |          time |
| --------------------------------------------------- | ------------: |
| Q8 kernel, 3584x1024x32 (8 back-to-back dispatches) |       0.30 ms |
| one dispatch + fence, waited to completion          |        2.4 ms |
| one dispatch + mapAsync, 1 KB ... 448 KB            | 2.4 ms (flat) |
| tiny 1-workgroup dispatch + fence                   |        0.1 ms |

The cost per GPU round trip is a **fixed ~2.4 ms independent of payload**, so
the number of round trips, not the bytes, dominates. Two consequences:
- Batching the independent projections of a layer (qkv/z/a/b, gate/up) into one
  submit cut the round trips from 192 to 108 per forward and took the forward
  from 3.21 s to **1.30 s** with 76/76 top-1 parity.
- Two further kernel rewrites (32x128 register tile, and a 4-token vec4 tile)
  measured **196 / 376 GMAC/s** and **376 / 268 GMAC/s**, i.e. the same wall as
  the shipped 32x32 tile (391 / 254 GMAC/s). With M=32 tokens the output tile
  is only 114k elements, so larger per-thread tiles starve occupancy (28
  workgroups vs 112). ~390 GMAC/s is the practical ceiling for this shape on
  this GPU (about 9% of its FP32 peak, normal for a skinny GEMM).

Work per generated token is fixed by the step count: 8 steps x 24.06 GMAC per
32-position forward / 32 tokens = **6.02 GMAC/token**. At 391 GMAC/s that is
**65 tok/s with zero overhead and every non-matmul op free**. Reaching 100
tok/s therefore needs either ~5 steps or a kernel above 600 GMAC/s; neither is
available at M=32 on this hardware.

The remaining gap to that ceiling is CPU work: the current forward is 1.30 s, of
which ~0.26 s is GPU round trips, ~0.12 s GPU compute and ~0.9 s is the wasm
side (GDN convolution, recurrence, norms, SiLU, attention). Moving those to
WGSL is the next step; it is what stands between 2 tok/s today and the ~65 tok/s
matmul bound.

## Where a forward actually goes (measured, GPU path)

Sub-stage timers on one forward, block 32 vs block 128:

| stage                            |   B=32 |   B=128 |
| -------------------------------- | -----: | ------: |
| GDN delta-rule recurrence (wasm) | 189 ms |  431 ms |
| GDN conv + SiLU (wasm)           | 107 ms |  235 ms |
| GPU round trips (group)          | 170 ms |  282 ms |
| GPU round trips (single)         | 373 ms |  603 ms |
| SiLU / norms                     |  14 ms |   28 ms |
| total                            | 853 ms | 1579 ms |

Both the wasm CPU work and the round trips scale with the block, which is why
block 64/128 only moved generation from 2.52 to 3.23/3.50 tok/s. The matmul on
the GPU is under 5% of a step; everything else is CPU or launch/readback
latency. A GPU-resident forward is therefore mandatory, not an optimisation.

## Why the block size is the lever

Plain f32 GEMM on the same tile (no dequant at all) measures 391 GMAC/s at M=32
and scales almost linearly with the token count, because the weight block is
amortised over more tokens:

| tokens | GMAC/s |
| -----: | -----: |
|     32 |    391 |
|     64 |    783 |
|    128 |   1503 |
|    256 |   3268 |

The Q8 kernel matches these numbers exactly, so dequantisation is free and the
limit is purely the GEMM shape. Since a forward costs about 60-80 ms of matmul
regardless of M, the cost per generated token is `steps x 80 ms / block`, i.e.
`640 ms / block` for 8 steps:

| block | tokens per forward | projected tok/s (matmul only) |
| ----: | -----------------: | ----------------------------: |
|    32 |                  4 |                            65 |
|    64 |                  8 |                           130 |
|   128 |                 16 |                           260 |

The 100 tok/s target is reachable at block >= 64 **provided the CPU work and the
round trips disappear**. A forward under 10 ms is not reachable on this GPU:
a single forward is >= 60 ms of matmul alone (24 GMAC at 391 GMAC/s), and 391
GMAC/s is already what a dequant-free f32 GEMM achieves at M=32.

## Task split

T1. GPU-resident activations: keep `hidden`, `normed`, `qkv`, `z`, `out` in GPU
buffers and let the matmul write in place, so a layer stops round-tripping.
Removes the 543 ms of waits at block 32.
T2. WGSL kernels for RMSNorm, SiLU-mul, residual add, the GDN conv + delta-rule
recurrence + gated norm, and attention. Removes the remaining ~400 ms.
T3. Logits: keep the vocabulary projection on the GPU and return only top-k,
avoiding a 31 MB readback at block 128.
T4. Raise the production block to 64/128 and re-run the 76-position top-1 gate
plus the end-to-end text check (gate unchanged).
T5. Re-measure generation tok/s in the browser.
