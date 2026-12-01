# WebGPU Q8 GEMM spike

Goal: is a WebGPU backend worth porting, and does Q8_0 stay quantized on the
device?

## Kernel

`webgpu/q8gemm.wgsl` keeps the GGUF layout: `wq` is the packed i8 quants
(4 per `u32`) and `ws` the f32 block scales. The shader dequantizes a 32-row x
32-column weight tile into workgroup memory once per 32-token tile, so each
weight is unpacked once and reused by every token. Activations stay f32 (no
`shader-f16`, which is missing on Pascal and ~80% of Linux devices), so
precision is *better* than the production i16 path.

Tile: 256 threads, 32 rows x 32 tokens, 1024 shared f32 per operand with a
`+1` bank-conflict pad, f32 accumulate per thread over 4 rows.

## Measured (real `blk.0.ffn_*` tensor bytes)

| device | shape | GMAC/s | vs wasm SIMD (19 GMAC/s) |
|---|---|---:|---:|
| NVIDIA GTX 1080, Vulkan | 3584x1024x32 (ffn gate/up) | **419** | 22x |
| NVIDIA GTX 1080, Vulkan | 1024x3584x32 (ffn down) | **313** | 16x |
| llvmpipe (software), Vulkan | 3584x1024x32 | 2.5 | 0.13x |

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
