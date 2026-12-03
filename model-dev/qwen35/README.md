# Qwen3.5-0.8B diffusion prototype

Status: **working local prototype + zero-shot Crowd distribution** (2026-12-01). This directory rebuilds a
diffusion LM from `Qwen/Qwen3.5-0.8B-Base` (not from the old 0.6B artifact and
not by attaching a LoRA to it). It is still a Python prototype: the browser
Theia runtime (`qwen3-dllm` GGUF + FriedFlaxia) does not consume this format
yet.

## What was built

- Qwen3.5-0.8B-Base (0.752B params, 24 layers: **18 GatedDeltaNet + 6 full
  attention**, vocab 248320) loaded with transformers 5.24.1 on one 8 GB GPU.
- **Bidirectional surgery**
  - full-attention layers: causal mask removed (padding-only mask);
  - GatedDeltaNet layers: forward + reverse scan, `out = orig(h) + g * flip(orig(flip(h)))`
    with a zero-initialised per-channel `rev_gate` (step 0 equals the original
    causal GDN).
- **Masked diffusion**: `<|mask|>` token added at id **248077** (the model
  embedding still covers it; the embedding is initialised from `<|fim_pad|>`).
  Block-wise confidence unmasking, `gen_len=64`, `block_len=16`, `thr=0.5`.
- **Full-parameter SFT is possible on this PC** with Adafactor +
  activation checkpointing (no LoRA): 2.5 s/step at seq 256, peak 7.1 GB.

## Measured results (RTX 2070 SUPER 8 GB)

Zero-shot (no diffusion training), `--gen-len 64 --thr 0.5`:

| prompt                                       | output (excerpt)                                                                                                                                                                                                  | steps | sec  | s/step |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- | ---- | ------ |
| Write one sentence about the sea.            | "The sea is a vast, dynamic, and often mysterious force that shapes the planet's geography and sustains life."                                                                                                    | 32    | 6.01 | 0.188  |
| Explain why the sky is blue in one sentence. | "The sky appears blue because the shorter wavelengths of light (blue) scatter more efficiently than longer wavelengths (red) by the tiny particles in the atmosphere, a phenomenon known as Rayleigh scattering." | 46    | 7.99 | 0.174  |
| What is the capital of France?               | "The capital of France is **Paris**."                                                                                                                                                                             | 15    | 2.60 | 0.173  |

Peak CUDA memory: **1.56 GB**. Raw JSON:
[`artifacts/proto-fla.json`](artifacts/proto-fla.json).

Six-prompt benchmark (`--gen-len 64 --thr 0.5`, `artifacts/proto-bench.json`):
Paris / Rayleigh scattering / rainbow colors are correct, `17 × 23 = 391`
is correct, and the Python-function answer is structurally partial. Step time
is stable at **~0.17 s/step**; total time depends on how many steps the
confidence threshold needs (15–61 steps for 64 tokens).



SFT smoke tests (full parameters, Adafactor, seq 192, grad-accum 4):

| data                                              | steps | eval loss before → after | note                                                 |
| ------------------------------------------------- | ----- | ------------------------ | ---------------------------------------------------- |
| `roneneldan/TinyStories`                          | 30    | 9.455 → 5.892            | loss drops, but generation becomes TinyStories-style |
| `tatsu-lab/alpaca` (whole text)                   | 50    | 9.185 → 3.859            | echoes the instruction format                        |
| `tatsu-lab/alpaca` (response-only, chat template) | 100   | 8.776 → 4.817            | still too little data; sample quality regresses      |

Conclusion from the smoke tests: the **full-parameter training path works on
this PC**, but these tiny datasets are not a usable SFT recipe. The zero-shot
bidirectional model is currently the best prototype output. Next data
candidate: `schneewolflabs/Inkling2-compact-thinking-SFT` (from
`model-dev/RESEARCH_PLAN.md`).

## Commands

```sh
# environment (created outside /tmp; /tmp is a 6.8 GB tmpfs)
uv venv /home/waipu/.venvs/theia --python 3.11
uv pip install --python /home/waipu/.venvs/theia/bin/python \
  --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python /home/waipu/.venvs/theia/bin/python \
  "transformers>=4.57" accelerate datasets safetensors huggingface_hub \
  numpy pillow tqdm flash-linear-attention

# generation / benchmark
CUDA_VISIBLE_DEVICES=1 /home/waipu/.venvs/theia/bin/python \
  model-dev/qwen35/proto_generate.py --gen-len 64 --thr 0.5 \
  --json-out model-dev/qwen35/artifacts/proto-fla.json

# full-parameter SFT smoke test
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/waipu/.venvs/theia/bin/python model-dev/qwen35/train_sft.py \
  --dataset tatsu-lab/alpaca --format alpaca \
  --max-steps 100 --seq-len 192 --lr 3e-5 \
  --out .models/qwen35-sft-alpaca-ro-100
```

## Files

| file                | purpose                                                                                                                     |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `proto_generate.py` | load Qwen3.5-0.8B-Base, bidirectional surgery, masked-diffusion benchmark                                                   |
| `train_sft.py`      | full-parameter Adafactor SFT, response-only option, saves HF + `diffusion_extras.pt`                                        |
| `dqwen/`            | vendored bidirectional/masked-diffusion core from the summerMC Diffusion-Qwen3.5 series (Apache-2.0). See `dqwen/NOTICE.md` |
| `artifacts/`        | measured JSON output (no weights)                                                                                           |
| `.models/`          | local checkpoints (git-ignored)                                                                                             |

## BD3LM block-diffusion experiment

The deployed zero-shot pin uses **causal GDN + block-causal full attention**
(`rev_gate = 0`). A separate experiment implements true block-wise
bidirectional GDN (`out = fwd_scan(h) + rev_gate * blockwise_reverse_scan(h)`)
and a BD3LM trainer/sampler for block=32:
- `experiments/bd3lm/` (`bd3lm_core.py`, `run.py`, `test_blockwise.py`)
- 8 invariance tests pass (no future-block leakage, forward state crosses
  blocks, reverse scan inside a block, block-causal mask)
- 8 GB GPU: 30 steps, seq 192, block 32 reached eval loss 8.818 → 6.083
  (MDLM baseline 8.654 → 6.253); peak 7.10 GB; 6.41 s/step
- `rev_gate` moved to ~3e-4 but the no-reverse ablation was slightly better;
  the quality benefit needs a real training budget.
- This experiment is **not in the deployed GGUF yet**.

## Spec

- [`spec.json`](spec.json): architecture, tokens, runtime, size caps.
- [`artifact.json`](artifact.json): immutable HF pin (repo/revision/file/SHA).
- `npm run validate:qwen35` (add `-- --verify-download` to hash the real file).

## Distributed pin

- HF: `RemydreScarlet/qwen3.5-0.8b-diffusion-GGUF`, revision
  `093cbc2dd4bddb4001035e73f7c1d7e016bd0e8e`, `qwen35-0.8b-diffusion-q8_0.gguf`
  (814,677,120 bytes, SHA-256
  `45b1938b10cf0dc00110f2363361d3842910ccdde7bcd4b820b2d6ee0a5717f6`).
- Crowd/Theia base pin: `models.dllm.modelId = qwen3.5-0.8b-diffusion` in
  `flaxia-crowd`'s FriedFlaxia manifest; Theia vendors `@flaxia/node` 0.11.8.
- The Crowd node `runTheiaInference` E2E produced a delta with
  `model: qwen3.5-0.8b-diffusion` from the GGUF via WASM.
- Crowd E2E result (real WASM + GGUF):
  [`artifacts/theia-crowd-e2e.json`](artifacts/theia-crowd-e2e.json).
- Block=32 E2E (32 underscores, 2 steps): **16.99 s**, 32 tokenProbs,
  [`artifacts/qwen35-block32.json`](artifacts/qwen35-block32.json).
- **Parallel decode** (Qwen3.5 only): commit every position with top-1
  confidence >= 0.5 per forward. Block=32 / steps=8 produces
  **"The capital of France is Paris."** in **18.3 s on the production
  session path** after eight-row tiling, a SIMD SiLU and an f32x4 dot flush
  (41.0 s before the kernel work; 23.3 s after the integer dot; 84.6 s is the
  uncached test seam). steps=6/4 collapse to a mixed continuation, so the
  default remains 8 steps.
- 65-token block: **6.92 s → 4.27 s** with Q8 x i16 integer dot, then
  **3.36 s** with eight-row activation-load sharing, then **3.17 s** with the
  SIMD SiLU, a 4096-row logits chunk and the f32x4 dot flush.
- Cold 32-token forward: **forward 3.09 s** (FFN 1.46 s, linear/GDN 1.36 s,
  full-attn 0.27 s), logits 0.58 s.
- Measured work per cold forward: **46.95 GMAC** (78 rows x 0.4976 GMAC plus
  32 x 0.2543 GMAC for the vocabulary projection), i.e. **~14.4 GMAC/s**
  end-to-end and ~19 GMAC/s inside the matmul. The Q8 kernel needs 4
  `i32x4.dot_i16x8` plus 3 `i32x4.add` per 32-MAC block, so 7 vector ops bound
  it at ~20 GMAC/s at 4.4 GHz: the single-thread SIMD path is saturated.
  Further gains need threads or WebGPU, not more SIMD. Measured variants that
  lost: 4x4/2x8 f32 tiles, a 16-row tile, chunked GDN, relaxed-simd (Q8 has no
  gain).
- Quantization parity: **76 positions, top-1 100%, top-5 5.00/5**, mean
  confidence delta 0.0000 vs the scalar f32 path.
- The forward pass is async and can hand each Q8 projection to a WebGPU
  backend (`@flaxia/node` 0.11.19). On a real GPU a single denoise step drops
  from 3.66 s to 2.12 s (forward 3.02 s -> 1.49 s) with top-1 parity, while
  browsers without WebGPU and the Node worker keep the wasm path.
- Single-thread wasm SIMD is now **compute-saturated** (~19 GMAC/s of a
  ~20 GMAC/s instruction bound); weight traffic is ~0.25 GB/s, far from the
  memory limit. The remaining levers are multiple threads (needs
  SharedArrayBuffer + COOP/COEP) or WebGPU.
- GDN prefix cache (64 tokens / two 32-token chunks / 4 steps):
  **43.8 s without session → 30.4 s with session** (~30% faster),
  [`artifacts/qwen35-cache.json`](artifacts/qwen35-cache.json).
  The cache helps across committed blocks; a step still forwards the active block.
## Quantization comparison (why Q8 is pinned)

| artifact        | size     | top-1 vs Q8 (163 positions) | top-5 overlap | WASM 32-token/2-step |
| --------------- | -------- | --------------------------- | ------------- | -------------------- |
| Q8_0            | 814.7 MB | baseline                    | 5/5           | 16.99 s              |
| Q4_0            | 438.7 MB | **79.75%**                  | 3.88/5        | 15.83 s              |
| Q4_0 + Q8 embed | 565.9 MB | **80.37%**                  | 3.98/5        | 15.63 s              |

Q4 saves ~340 MB but only ~7–8% wall time in WASM and changes one in five
top-1 positions. Q8 remains the pin. `--embed-quant q8_0` is available for a
memory-constrained deployment if the 20% divergence is acceptable.
- **Performance caveat**: one WASM forward over a short prompt took about
  10 seconds; 4 tokens / 2 steps took 20.4 seconds. GDN prefix caching
  reduced a 64-token/two-chunk test from 43.8 s to 30.4 s, but Theia's <5 s
  gate is still not met. SIMD GDN kernels and fewer per-token allocations are
  the next optimizations.
- The model is **zero-shot** (no diffusion SFT).

## Limitations / next steps

1. **This is MDLM-style full bidirectional diffusion, not Theia's BD3LM
   block diffusion.** Theia uses block=32 and a block-causal mask. The next
   model milestone is block-wise bidirectional GDN (forward state across
   blocks + reverse scan inside a block) and the BD3LM trainer.
2. **No GGUF yet.** FriedFlaxia expects `qwen3-dllm` with dense full attention.
   Qwen3.5 GDN needs a new GGUF variant and Rust/WASM kernels (conv1d, gated
   delta rule, RMSNormGated, output gate, partial RoPE / mrope).
3. **Deployment**: the Theia app builds and previews locally
   (`npm run build`, `npm run preview`). This repository explicitly says not to
   make a public deployment without auth/rate limiting, so the model prototype
   is not wired into a public deploy yet.
4. **1M context**: Qwen3.5-0.8B is trained for 256K (`max_position_embeddings
   262144`). Extending to 1M is a separate training task.
5. The SFT runs above are compute smoke tests, not a quality recipe.
