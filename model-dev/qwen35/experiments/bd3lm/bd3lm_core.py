"""BD3LM-compatible block diffusion for Qwen3.5 (GatedDeltaNet + full attention).

This is a self-contained experiment layer on top of ``../dqwen/core.py`` (the
global-MDLM prototype).  It changes exactly two things:

1. **Block-wise bidirectional GatedDeltaNet**

   * the forward delta-rule scan runs over the *whole* sequence, so recurrent
     state and the causal conv1d carry across block boundaries (left context);
   * the reverse scan is run **inside each block only**, starting from a zero
     recurrent state at the block's right edge.  Tokens are grouped into
     independent rows of the batch (``reshape -> batch = B * n_blocks``), so the
     reverse path can never see a future block;
   * both paths are fused with a zero-initialised per-channel ``rev_gate``, so
     step 0 equals the original (causal, forward-only) Qwen3.5 GDN.

2. **BD3LM block-causal attention mask** for the full-attention layers:
   block-diagonal bidirectional inside a block, causal across blocks.

Semantics recap (BD3LM, block size B):
    token i may attend to token j  <=>  block(j) <= block(i)
i.e. it sees all of its own block (both directions) plus every earlier block.

Nothing outside this directory is modified; ``dqwen.core`` is imported read-only.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
Q35_ROOT = HERE.parent.parent  # experiments/bd3lm -> model-dev/qwen35
if str(Q35_ROOT) not in sys.path:
    sys.path.insert(0, str(Q35_ROOT))

from dqwen.core import (  # noqa: E402
    DiffusionLM,
    _chunked_ce,
    find_lm_head,
    find_text_model,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
)


# --------------------------------------------------------------------------------------
# 1. block-wise bidirectional GatedDeltaNet
# --------------------------------------------------------------------------------------
def _patch_blockwise_deltanet(mod: Qwen3_5GatedDeltaNet, hidden_size: int, block_size: int):
    """out = fwd_scan(h) + rev_gate * blockwise_reverse_scan(h).

    ``fwd_scan`` is the unmodified causal delta rule over the full sequence.
    ``blockwise_reverse_scan`` reverses time *inside each block of block_size
    tokens* and runs the same delta rule on each block independently
    (batch dimension = B * n_blocks), so no future block can leak in.
    """
    if getattr(mod, "_bd3lm_patched", False):
        return
    orig_forward = mod.forward
    ref = next(mod.parameters())
    mod.block_size = int(block_size)
    mod.bd3lm_reverse = True  # ablation switch (False -> plain causal GDN)
    mod.rev_gate = nn.Parameter(torch.zeros(hidden_size, device=ref.device, dtype=torch.float32))
    mod._bd3lm_patched = True

    def forward(hidden_states, cache=None, attention_mask=None, **kwargs):
        y = orig_forward(hidden_states, cache=None, attention_mask=attention_mask, **kwargs)
        if not getattr(mod, "bd3lm_reverse", True):
            return y

        B, L, D = hidden_states.shape
        bs = mod.block_size
        pad = (-L) % bs
        h = hidden_states
        m = attention_mask
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
            if m is not None:
                if m.ndim != 2:
                    raise RuntimeError(f"unexpected GDN attention_mask shape {tuple(m.shape)}")
                m = F.pad(m, (0, pad))  # padded slots are masked -> neutral for conv/state
        nb = (L + pad) // bs

        # [B, nb, bs, D] -> [B*nb, bs, D], then reverse time inside every block.
        hb = h.reshape(B * nb, bs, D).flip(1)
        mb = m.reshape(B * nb, bs).flip(1) if m is not None else None
        yb = orig_forward(hb, cache=None, attention_mask=mb, **kwargs)
        # [B*nb, bs, D] -> [B, nb, bs, D] -> un-reverse -> [B, L, D]
        y_r = yb.reshape(B, nb, bs, D).flip(2).reshape(B, L + pad, D)[:, :L]

        gate = mod.rev_gate.to(device=y.device, dtype=y.dtype)
        return y + gate * y_r

    mod.forward = forward


def patch_blockwise_bidirectional(model: nn.Module, block_size: int = 32, reverse: bool = True) -> dict:
    """In-place surgery: block-causal full attention + block-wise reverse GDN."""
    n_full = n_delta = 0
    text = find_text_model(model)
    hidden = text.config.hidden_size
    for m in text.modules():
        if isinstance(m, Qwen3_5Attention):
            m.is_causal = False  # the block-causal mask is passed explicitly
            n_full += 1
        elif isinstance(m, Qwen3_5GatedDeltaNet):
            _patch_blockwise_deltanet(m, hidden, block_size)
            m.bd3lm_reverse = bool(reverse)
            n_delta += 1
    return {
        "block_size": block_size,
        "full_attention_layers": n_full,
        "deltanet_layers": n_delta,
        "deltanet_reverse": reverse,
    }


def rev_gate_state(model: nn.Module) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith("rev_gate")}


def load_rev_gates(model: nn.Module, state: dict):
    params = dict(model.named_parameters())
    missing = []
    for n, v in state.items():
        if n in params:
            params[n].data.copy_(v.to(params[n].dtype))
        else:
            missing.append(n)
    return missing


# --------------------------------------------------------------------------------------
# 2. masks
# --------------------------------------------------------------------------------------
def block_causal_mask(
    pad2d: Optional[torch.Tensor],
    seq_len: int,
    block_size: int = 32,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """[B, 1, L, L] bool mask, True = attend.

    block(j) <= block(i)  ->  block-diagonal bidirectional, causal across blocks.
    Padded keys are never attended; padded query rows attend to themselves so
    sdpa does not produce NaN rows.
    """
    dev = pad2d.device if pad2d is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = pad2d.shape[0] if pad2d is not None else 1
    idx = torch.arange(seq_len, device=dev)
    blk = idx // block_size
    allow = (blk[:, None] >= blk[None, :])[None, None]  # [1, 1, L, L] True = attend
    eye = torch.eye(seq_len, dtype=torch.bool, device=dev)[None, None]
    if pad2d is not None:
        a = pad2d.bool()  # [B, L]
        allow = allow & a[:, None, None, :]           # never attend to padded keys
        allow = allow | (~a[:, None, :, None] & eye)  # padded query rows self-attend
    else:
        allow = allow.expand(B, 1, seq_len, seq_len)
    return allow.contiguous()


class BlockDiffusionLM(DiffusionLM):
    """DiffusionLM whose full-attention layers use the BD3LM block-causal mask."""

    def __init__(self, lm: nn.Module, mask_id: int, block_size: int = 32,
                 init_mask_from_token: Optional[int] = None):
        super().__init__(lm, mask_id=mask_id, init_mask_from_token=init_mask_from_token)
        self.block_size = int(block_size)

    def build_masks(self, attn2d: Optional[torch.Tensor], dtype=torch.bfloat16, seq_len: Optional[int] = None):
        L = attn2d.shape[1] if attn2d is not None else seq_len
        if L is None:
            raise ValueError("build_masks needs attn2d or seq_len")
        full = block_causal_mask(attn2d, L, self.block_size, dtype)
        linear = attn2d.long() if attn2d is not None else None
        return {"full_attention": full, "linear_attention": linear}

    def hidden(self, input_ids, attn2d=None, fusion: Optional[Callable] = None, prefix_len=None):
        emb = self.embed(input_ids)
        if fusion is not None:
            emb = fusion(emb, prefix_len)
        out = self.text(
            inputs_embeds=emb,
            attention_mask=self.build_masks(attn2d, emb.dtype, seq_len=input_ids.shape[1]),
            use_cache=False,
        )
        return out.last_hidden_state


# --------------------------------------------------------------------------------------
# 3. BD3LM loss
# --------------------------------------------------------------------------------------
def bd3lm_loss(
    dlm: BlockDiffusionLM,
    input_ids: torch.Tensor,       # [B, L]
    resp_mask: torch.Tensor,       # [B, L] bool
    t_min: float = 0.05,
    weighting: str = "elbo",       # "elbo" -> 1/t (BD3LM/LLaDA), "uniform" -> 1
    per_block_t: bool = False,     # sample t per (row, block) instead of per row
    gen=None,                      # optional torch.Generator for reproducibility
    forced_masked: Optional[torch.Tensor] = None,
):
    """Standard BD3LM objective on top of the block-causal mask.

        L = E_t E_{x_t} [ (1/t) * sum_{i in MASK} CE(x0_i | x_t) / n_resp ]

    The normalisation matches ``dqwen.core.masked_diffusion_loss`` exactly, so the
    MDLM and BD3LM runs in this experiment are directly comparable.
    """
    B, L = input_ids.shape
    dev = input_ids.device
    resp_mask = resp_mask.clone()
    resp_mask[:, 0] = False
    bs = dlm.block_size

    if forced_masked is None:
        if per_block_t:
            nb = math.ceil(L / bs)
            t_blk = torch.rand(B, nb, device=dev, generator=gen) * (1 - t_min) + t_min
            t_tok = t_blk.repeat_interleave(bs, dim=1)[:, :L]
            masked = (torch.rand(B, L, device=dev, generator=gen) < t_tok) & resp_mask
            t = t_tok
        else:
            t = torch.rand(B, device=dev, generator=gen) * (1 - t_min) + t_min
            masked = (torch.rand(B, L, device=dev, generator=gen) < t[:, None]) & resp_mask
            t_tok = t[:, None].expand(B, L)
        none = masked.sum(1) == 0
        if none.any():
            idx = torch.multinomial(resp_mask[none].float() + 1e-9, 1, generator=gen).squeeze(1)
            rows = none.nonzero(as_tuple=True)[0]
            masked[rows, idx] = True
    else:
        masked = forced_masked & resp_mask
        t = masked.sum(1).float() / resp_mask.sum(1).clamp(min=1)
        t = t.clamp(min=t_min)
        t_tok = t[:, None].expand(B, L)

    noisy = torch.where(masked, torch.full_like(input_ids, dlm.mask_id), input_ids)
    h = dlm.hidden(noisy, None)

    b_idx, j_idx = masked.nonzero(as_tuple=True)
    hs = h[b_idx, j_idx - 1]
    tgt = input_ids[b_idx, j_idx]
    ce = _chunked_ce(dlm.head, hs, tgt)

    w = 1.0 / t_tok[b_idx, j_idx] if weighting == "elbo" else torch.ones_like(ce)
    n_resp = resp_mask.sum(1).clamp(min=1).float()
    loss = (w * ce / n_resp[b_idx]).sum() / B
    return loss, {
        "ce": ce.mean().detach(),
        "n_masked": int(masked.sum()),
        "t": t.mean().detach() if t.ndim == 1 else t.mean().detach(),
    }


# --------------------------------------------------------------------------------------
# 4. BD3LM sampler
# --------------------------------------------------------------------------------------
def chunk_bounds(prompt_len: int, gen_len: int, block_size: int):
    """Generation chunks aligned to absolute position 0 (same grid as training).

    Train and inference must share the block grid: the mask is
    ``pos // block_size``, so a chunk may start mid-block and ends at the next
    block boundary.
    """
    start = prompt_len
    end = prompt_len + gen_len
    while start < end:
        hi = min(((start // block_size) + 1) * block_size, end)
        yield start, hi
        start = hi


@torch.no_grad()
def bd3lm_generate(
    dlm: BlockDiffusionLM,
    prompt_ids: torch.Tensor,       # [1, P]
    gen_len: int = 64,
    block_size: int = 32,
    thr: float = 0.5,               # confidence threshold per commit
    steps_per_block: Optional[int] = None,  # fixed commit schedule instead of thr
    temperature: float = 0.0,
    eos_id: Optional[int] = None,
    trace: bool = False,
):
    """Block-by-block unmasking. History stays clean, current block is noisy.

    Returns (tokens [1, gen_len], stats dict).
    """
    assert prompt_ids.shape[0] == 1
    dev = prompt_ids.device
    P = prompt_ids.shape[1]
    resp = torch.full((1, gen_len), dlm.mask_id, dtype=torch.long, device=dev)
    x = torch.cat([prompt_ids, resp], dim=1)
    steps = 0
    log = []
    for lo, hi in chunk_bounds(P, gen_len, block_size):
        still = int((x[0, lo:hi] == dlm.mask_id).sum())
        if still == 0:
            continue
        if steps_per_block:
            base, rem = divmod(still, max(1, steps_per_block))
            schedule = [base + (1 if i < rem else 0) for i in range(steps_per_block)]
        else:
            schedule = None
        k_iter = 0
        while (x[0, lo:hi] == dlm.mask_id).any():
            h = dlm.hidden(x, None)
            pos = torch.arange(lo, hi, device=dev)[x[0, lo:hi] == dlm.mask_id]
            lg = dlm.head(h[0, pos - 1]).float()  # shift: predict j from j-1
            if temperature > 0:
                g = -torch.log(-torch.log(torch.rand_like(lg).clamp_min(1e-10)).clamp_min(1e-10))
                cand = (lg / temperature + g).argmax(-1)
            else:
                cand = lg.argmax(-1)
            prob = F.softmax(lg, -1).gather(-1, cand[:, None]).squeeze(-1)
            if schedule is not None:
                k = max(1, min(schedule[min(k_iter, len(schedule) - 1)], pos.numel()))
            else:
                keep = prob >= thr
                if not keep.any():
                    keep[prob.argmax()] = True
                k = int(keep.sum())
            k = min(k, pos.numel())
            top = prob.topk(k).indices
            x[0, pos[top]] = cand[top]
            steps += 1
            k_iter += 1
            if trace:
                log.append({"chunk": [lo, hi], "committed": k, "remaining": int(pos.numel()) - k})
            if eos_id is not None and (x[0, P:hi] == eos_id).any() and not (x[0, P:hi] == dlm.mask_id).any():
                break
        if eos_id is not None and (x[0, P:hi] == eos_id).any():
            break
    out = x[:, P:].clone()
    if eos_id is not None:
        hit = (out[0] == eos_id).nonzero(as_tuple=True)[0]
        if hit.numel() > 0:
            out[0, hit[0]:] = eos_id
    return out, {"steps": steps, "trace": log}
