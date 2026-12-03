# BD3LM (block=32) on the Qwen3.5-0.8B diffusion prototype

Status: **the block-wise bidirectional GDN change is correct and it runs end-to-end
on the 8 GB GPU.** Unit-level invariance tests pass, the BD3LM trainer and sampler
run, and the measured cost is a ~1.9× slower GDN mixer (memory is unchanged).

Experiment dir: `theia/model-dev/qwen35/experiments/bd3lm/` (nothing outside it
was modified; `../dqwen` is imported read-only through `sys.path`).

Hardware: RTX 2070 SUPER, 8 GB (idx 1), PyTorch fp16, `expandable_segments:True`.

---

## 1. What was implemented

`bd3lm_core.py` adds two things on top of the existing MDLM prototype.

### 1.1 Block-wise bidirectional GatedDeltaNet

Per layer, with per-channel zero-initialised `rev_gate` (`g`):

```
out = fwd_scan(h) + g * blockwise_reverse_scan(h)
```

- `fwd_scan(h)` = the unmodified causal delta rule (plus causal conv1d) over the
  **whole** sequence, so the recurrent state and the 4-wide conv carry across
  block boundaries. This is the "left context", exactly like the causal part of
  the BD3LM mask.
- `blockwise_reverse_scan(h)` = the same delta rule, applied to each block of
  `block_size` tokens **reversed in time and independently**:

  ```python
  hb = h.reshape(B * n_blocks, block, D).flip(1)   # each block = its own batch row
  yb = orig_forward(hb, cache=None, attention_mask=mask.reshape(...).flip(1))
  y_r = yb.reshape(B, n_blocks, block, D).flip(2).reshape(B, L, D)
  ```

  Every block starts from a **zero recurrent state at its right edge**, so it can
  only see tokens inside its own block. This is the "right context inside the
  block". No future block can leak in (tested below).
- `g = 0` at init ⇒ the layer is bit-identical to the original causal Qwen3.5 GDN
  (tested). Padding is zero-masked, so partial trailing blocks are neutral.

### 1.2 BD3LM block-causal mask for the full-attention layers

`allow[i, j] = (j // block) <= (i // block)` — block-diagonal bidirectional inside
a block, causal across blocks, padded keys never attended (padded query rows
self-attend to avoid NaN rows in SDPA). The 6 full-attention layers get this 4-D
bool mask; `is_causal=False`.

### 1.3 Loss and sampler

- `bd3lm_loss`: `L = E_t E_{x_t}[(1/t)·Σ_{i∈MASK} CE(x0ᵢ|x_t)/n_resp]`, i.e. the
  same normalisation as `dqwen.core.masked_diffusion_loss`, so the MDLM and BD3LM
  runs here are directly comparable. `t ~ U(0.05, 1)` per row, masking uniform over
  the response region, optional per-block `t`.
- `bd3lm_generate`: threshold unmasking one 32-token chunk at a time. Chunk
  boundaries are on the **absolute** `pos // 32` grid (same grid as training), so
  the first chunk can start mid-block right after the prompt. Prompt + committed
  history are clean; only the current block is noisy.

---

## 2. Correctness evidence

`CUDA_VISIBLE_DEVICES=1 python test_blockwise.py` (full log:
`artifacts/test_blockwise.log`, tiny random Qwen3.5 config, no weights needed):

```
[PASS] T1 rev_gate=0 == original causal GDN  (max|d|=0.000e+00)
[PASS] T2 no future-block leakage in GDN reverse  (max|d| past=0.000e+00)
[PASS] T3 same-block bidirectional (left tokens see j)  (max|d|=4.286e-01)
[PASS] T4 forward state carries across blocks (right tokens see j)  (max|d|=6.210e-01)
[PASS] T5 batched block reverse == per-block loop  (max|d|=0.000e+00)
[PASS] T6 block-causal mask == blk(j)<=blk(i) + pad rules  (shape=(20, 20))
[PASS] T6b 0->0 yes, 0->1 yes (same block)
[PASS] T6c 1->0 yes (same block bidirectional)
[PASS] T6d 0->8 no (future block)
[PASS] T6e 8->0 yes (previous block)
[PASS] T6f 8->15 no (future block)
[PASS] T7 full BD3LM model: future block cannot change earlier-block hiddens  (max|d|=0.000e+00)
[PASS] T8 control: global-MDLM (full bidirectional) model does leak  (max|d|=3.487e-01)
all checks passed
```

T1 is the important one: with `rev_gate=0` the patched model reproduces the
original AR-pretrained causal GDN bit-exactly, so the surgery is a no-op at step 0.
T7 is the end-to-end guarantee (whole model, `rev_gate=1`): editing a token in
block 2 changes **nothing** in blocks 0–1. T8 is the control showing the old
global-MDLM model does leak, i.e. T7 is not vacuous.

---

## 3. Measured runs (RTX 2070 SUPER 8 GB, batch 1, seq 192, grad-accum 4, Adafactor, fp16)

Data: `roneneldan/TinyStories`, `validation` split, whole text, 8 fixed eval rows
(snapshot in `artifacts/data-roneneldan_TinyStories-validation.json` so both modes
see identical text). Eval mask is **fixed** (seed 1234, p=0.5) and identical for
before/after. 30 optimizer steps = 120 examples total.

| run                                                 | eval loss (weighted) | eval CE       | peak alloc / reserved | mean s/step | train wall |
| --------------------------------------------------- | -------------------- | ------------- | --------------------- | ----------- | ---------- |
| MDLM baseline (global bidir.)                       | 8.654 → **6.253**    | 8.650 → 6.240 | 7.103 / 7.302 GB      | 4.99        | 150 s      |
| **BD3LM block=32**                                  | 8.818 → **6.083**    | 8.808 → 6.071 | 7.103 / 7.323 GB      | 6.41        | 192 s      |
| BD3LM, block mask but **no reverse GDN** (ablation) | 8.818 → **5.822**    | 8.808 → 5.828 | 7.103 / 7.212 GB      | 3.34        | 100 s      |
- `rev_gate` after 30 steps: `mean|g| ≈ 3.3e-4`, `max|g| ≈ 1.9e-3`, all 18 layers
  non-zero ⇒ the block reverse path is trainable (gradient flows), it is just far
  from converged.
- Zero-shot (`--steps 0`): MDLM eval loss 8.654, BD3LM 8.818. BD3LM starts slightly
  worse because the block-causal mask removes cross-block right-context that the
  fully bidirectional prototype had.
- Peak memory is **identical** for MDLM and BD3LM (7.103 GB). The peak is the
  Adafactor step for the tied 254 M-param embedding (a ~1 GB fp32 temporary), not
  the model forward. The reverse scan only costs time.
- Generation peak (no training, `gen_len=64`): **2.92 GB** for both modes (model
  load + eval alone is 1.51 GB).

### Longer context (Theia trains at 512)

| run                                                        | peak alloc / reserved | s/step |
| ---------------------------------------------------------- | --------------------- | ------ |
| BD3LM seq 512, forward/backward only (no optim step)       | 4.553 / 4.746 GB      | 16.4   |
| BD3LM seq 512, **full** 1 optimizer step × 4 micro-batches | 7.097 / 7.294 GB      | 16.9   |

So block=32 / seq=512 full-parameter training also fits, with ~0.8 GB headroom.

### Cost breakdown

`t`-step cost: MDLM 4.99 s, BD3LM 6.41 s, BD3LM-without-reverse 3.34 s. The block
reverse scan adds **3.07 s/step**, versus **1.65 s/step** for the full-sequence
reverse in the MDLM baseline, i.e. the block-wise reverse is **1.86×** the global
one. Single real GDN layer (`hidden=1024`, 16 heads, fwd+bwd, batch 1):

| shape                                    | ms                |
| ---------------------------------------- | ----------------- |
| full sequence, 192 tokens, 1 row         | 17.35             |
| 6 blocks of 32, 6 rows (block reverse)   | 29.67 (**1.71×**) |
| full sequence, 512 tokens, 1 row         | 43.68             |
| 16 blocks of 32, 16 rows (block reverse) | 77.94 (**1.78×**) |

The extra cost comes from re-running all 18 GDN layers with `batch = n_blocks`
(6× more kernel launches + the chunked delta rule pads every 32-token row to its
64-token chunk). This is the main known inefficiency (see limitations).

---

## 4. Generation

Same threshold sampler for both modes (`thr=0.5`, block 32, `gen_len=64`), so only
the mask differs.

### Zero-shot (no diffusion training) — quality is still fine

| prompt                                       | MDLM                                                                                                                                                                                                | BD3LM                                                                                                                                                  |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Write one sentence about the sea.            | "The sea is a vast, dynamic, and often mysterious force that shapes the planet's geography and sustains life." (40 steps, 7.1 s)                                                                    | "The sea is a vast, dynamic, and often mysterious force that shapes the planet and defines human existence." (40 steps, 8.6 s)                         |
| What is the capital of France?               | "The capital of France is **Paris**." (12 steps, 2.1 s)                                                                                                                                             | "The capital of France is **Paris**." (12 steps, 2.6 s)                                                                                                |
| Explain why the sky is blue in one sentence. | "…shorter wavelengths of light (blue) scatter more efficiently than longer wavelengths (red) by the tiny particles in the atmosphere, a phenomenon known as Rayleigh scattering." (39 steps, 6.8 s) | "…shorter wavelengths of light are scattered more efficiently by the Earth's atmosphere, while the longer wavelengths are absorbed…" (39 steps, 8.4 s) |

Generation runs for BD3LM at every block boundary (block-aligned chunking is
exercised: the response starts mid-block after the prompt).

### After 30 steps on TinyStories (120 examples) — collapses, as expected

All three variants degrade to TinyStories n-gram repetition, e.g. BD3LM:
`"Suddenly she was scared and scared. They had a little girl named Tim was Tim was…"`,
MDLM: `"From the beach and the beach. The beach was the beach and…"`. This matches
the existing prototype README note that 30–100 steps on these small corpora is a
compute smoke test, **not** a quality recipe. The before/after loss numbers above
are therefore evidence that the training path works, not that the model improved.

---

## 5. Commands

```sh
cd /home/waipu/flaxian/theia/model-dev/qwen35/experiments/bd3lm

# 1. correctness (no weights, ~10 s)
CUDA_VISIBLE_DEVICES=1 /home/waipu/.venvs/theia/bin/python test_blockwise.py

# 2. MDLM baseline: 30 steps, seq 192, grad-accum 4
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/waipu/.venvs/theia/bin/python run.py --mode mdlm \
  --steps 30 --grad-accum 4 --seq-len 192 --split validation

# 3. BD3LM block=32: same data / seed / steps / lr
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/waipu/.venvs/theia/bin/python run.py --mode bd3lm \
  --steps 30 --grad-accum 4 --seq-len 192 --split validation

# 4. ablation: block-causal attention, no block reverse scan
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/waipu/.venvs/theia/bin/python run.py --mode bd3lm --no-reverse \
  --steps 30 --grad-accum 4 --seq-len 192 --split validation

# 5. zero-shot generation only / Theia-length memory check
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/waipu/.venvs/theia/bin/python run.py --mode bd3lm --steps 0 --split validation
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/waipu/.venvs/theia/bin/python run.py --mode bd3lm \
  --steps 1 --grad-accum 4 --seq-len 512 --split validation
```

## 6. Files

| file                           | purpose                                                                                                   |
| ------------------------------ | --------------------------------------------------------------------------------------------------------- |
| `bd3lm_core.py`                | block-wise bidirectional GDN patch, block-causal mask, `BlockDiffusionLM`, `bd3lm_loss`, `bd3lm_generate` |
| `test_blockwise.py`            | T1–T8 invariance/equivalence tests                                                                        |
| `run.py`                       | one trainer for `--mode mdlm\|bd3lm` (+ `--no-reverse`, `--bench-only`), writes JSON                      |
| `artifacts/*.json`             | measured runs (losses, memory, timings, samples, rev-gate stats)                                          |
| `artifacts/*.rev_gates.pt`     | learned per-channel gates (18 × 1024) per run                                                             |
| `artifacts/test_blockwise.log` | correctness test output                                                                                   |

---

## 7. Known limitations

1. **Reverse scan is ~1.8× the cost of the global reverse** (3.07 vs 1.65 s/step at
   seq 192; 29.7 vs 17.4 ms per GDN layer). Batching `n_blocks` blocks as separate
   rows multiplies kernel launches, and `torch_chunk_gated_delta_rule` pads each
   32-token row to its 64-token chunk. A fused recurrent kernel with `cu_seqlens`
   over the packed blocks (conv applied per block) would cut most of this; not
   implemented here.
2. **`rev_gate` is barely trained.** After 120 examples `|g| ≈ 3e-4`; the block
   reverse path is a small perturbation, and the ablation without it has a slightly
   _lower_ eval loss. Any claim about the quality benefit of block-wise reverse GDN
   needs a real training budget.
3. **The loss drop is dominated by the mask-embedding warm start**, not by block
   diffusion. One optimizer step at `lr=1e-4` already moves the eval loss
   8.818 → 5.454 (at `lr=1e-6`: 8.818 → 8.298; at `lr=0`: unchanged). The mask
   embedding starts from `<|fim_pad|>` and is the only fast path to lower CE.
   Losses are comparable across modes but are not a quality metric at this scale.
4. **Training uses noisy history, inference uses clean history.** `bd3lm_loss`
   masks uniformly over the response (standard BD3LM, `t` per row), so previous
   blocks are partially masked during training while generation keeps them clean.
   Theia C3 ("current block only, clean history") holds at inference; a
   clean-history training variant (`--per-block-t` + clean prefix) is not
   implemented.
5. **Sampler differs from the Theia executor.** Here a whole block is unmasked by
   confidence threshold; Theia's `denoiseChunk` commits exactly one token per
   forward. The mask math is shared, the commit policy is not.
6. **Block grid must be absolute.** Training uses `pos // 32` and the sampler chunks
   on the same grid (first chunk may start mid-block after the prompt). A deploy
   that chunks from the response start would see a mask it was not trained on.
7. **8 GB is tight and shared-host sensitive.** The 7.10 GB peak is the Adafactor
   temporary for the tied embedding. A concurrent 2.5 GB process on the same GPU
   made the BD3LM run OOM in `opt.step()` (reproduced, then passed once the GPU was
   free). A chunked/low-memory optimizer, 8-bit optimizer or LoRA would be needed
   on a shared card.
8. **Still not deployable.** No GGUF/WASM kernels for GDN, and nothing in the
   Theia runtime consumes this format; this experiment only proves the Python-side
   model/training/sampling path is BD3LM-compatible.
