"""Unified loader for the summerMC Diffusion series (same API as Diffusion-Qwen3.8-27B's dqwen.hub).

    import sys; from huggingface_hub import snapshot_download
    path = snapshot_download("summerMC/<repo>"); sys.path.insert(0, path)
    from dqwen.hub import load_pretrained, generate, stream
    dlm, tok = load_pretrained(path)
    print(generate(dlm, tok, "What is the capital of France?", gen_len=128, thr=0.9))

Detects the repo layout automatically:
  * diffusion_extras.pt + diffusion_config.json   (Diffusion-Qwen3.5-4B)
  * dqwen_rev_gates.safetensors                   (Diffusion-Qwen3.5-9B)
  * dllm_extras.pt                                (Diffusion-Qwen3.8-27B layout)
If fusion.pt and dqwen/bart_fusion.py are present, BART refinement is enabled (use_bart=True).
"""
from __future__ import annotations

import json
import os
from typing import Iterator, Optional

import torch
import torch.nn.functional as F

from .core import DiffusionLM, load_rev_gates, patch_bidirectional

EOS_TOKEN = "<|im_end|>"


def _read_extras(path: str) -> dict:
    """Returns {'rev_gates', 'mask_id', 'mask_embed'?, 'eos_token'?, 'bidirectional'?} from any series layout."""
    cfg = {}
    for name in ("diffusion_config.json", "dllm_config.json"):
        p = os.path.join(path, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                cfg = json.load(f)
            break
    out = {"eos_token": cfg.get("eos_token", EOS_TOKEN), "bidirectional": cfg.get("deltanet_bidirectional", True)}
    for name in ("diffusion_extras.pt", "dllm_extras.pt", "extras.pt"):
        p = os.path.join(path, name)
        if os.path.exists(p):
            ex = torch.load(p, map_location="cpu")
            out.update(rev_gates=ex["rev_gates"], mask_id=int(ex["mask_id"]), mask_embed=ex.get("mask_embed"))
            return out
    p = os.path.join(path, "dqwen_rev_gates.safetensors")
    if os.path.exists(p):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(p, "pt") as f:
            meta = f.metadata() or {}
        out.update(rev_gates=load_file(p), mask_id=int(meta["mask_id"]), mask_embed=None)
        return out
    raise FileNotFoundError(f"No diffusion extras (rev gates / mask id) found in {path}")


def load_pretrained(path: str, device: str = "cuda", dtype=torch.bfloat16, load_in_4bit: bool = False,
                    with_bart: bool = True):
    """Load a series checkpoint as a diffusion LM. Returns (dlm, tok)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ex = _read_extras(path)
    tok = AutoTokenizer.from_pretrained(path)
    kw = dict(dtype=dtype, attn_implementation="sdpa", device_map={"": 0} if device == "cuda" else None)
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype)
    lm = AutoModelForCausalLM.from_pretrained(path, **kw).eval()
    lm.config.use_cache = False

    patch_bidirectional(lm, ex["bidirectional"])
    missing = load_rev_gates(lm, ex["rev_gates"])
    if missing:
        raise RuntimeError(f"rev_gate keys not matched: {missing[:3]}")
    dlm = DiffusionLM(lm, mask_id=ex["mask_id"])            # mask_embed initialised from the embedding row
    if ex.get("mask_embed") is not None:
        dlm.mask_embed.data.copy_(ex["mask_embed"].to(dlm.mask_embed.device, dlm.mask_embed.dtype))
    dlm.eval().requires_grad_(False)
    dlm.eos_id = tok.convert_tokens_to_ids(ex["eos_token"])

    dlm.bart = None
    fp = os.path.join(path, "fusion.pt")
    if with_bart and os.path.exists(fp):
        try:
            from transformers import AutoTokenizer as _AT, BartForConditionalGeneration
            from .bart_fusion import BartFusion, bart_encode  # noqa: F401
            bart_id = "facebook/bart-base"
            bart = BartForConditionalGeneration.from_pretrained(bart_id, dtype=torch.float32).to(dlm.mask_embed.device).eval()
            fusion = BartFusion(qwen_dim=dlm.hidden_size, bart_dim=bart.config.d_model).to(dlm.mask_embed.device)
            fusion.load_state_dict(torch.load(fp, map_location="cpu"))
            dlm.bart = (bart, _AT.from_pretrained(bart_id), fusion.eval())
        except Exception as e:  # BART refinement is optional
            print(f"[dqwen.hub] BART fusion not loaded ({e}); generate() runs without refinement")
    return dlm, tok


# --------------------------------------------------------------------------------------------------
def _prompt_ids(dlm, tok, prompt: str) -> torch.Tensor:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=dlm.mask_embed.device)


@torch.no_grad()
def stream(dlm: DiffusionLM, tok, prompt: str, gen_len: int = 128, thr: float = 0.9, block_len: int = 32,
           max_steps: Optional[int] = None, fusion_fn=None, init: Optional[torch.Tensor] = None
           ) -> Iterator[tuple]:
    """Confidence-threshold parallel unmasking, block by block.
    Each step commits every masked token in the current block whose confidence >= thr (at least one).
    Yields (ids[1, gen_len], newly_committed_positions, step). Undecided tokens are dlm.mask_id."""
    p = _prompt_ids(dlm, tok, prompt)
    P = p.shape[1]
    resp = init.clone().to(p.device) if init is not None else torch.full((1, gen_len), dlm.mask_id, device=p.device)
    gen_len = resp.shape[1]
    x = torch.cat([p, resp], 1)
    dlm._last_conf = torch.ones(1, gen_len, device=p.device)
    step = 0
    for lo in range(P, P + gen_len, block_len):
        hi = min(lo + block_len, P + gen_len)
        while (x[0, lo:hi] == dlm.mask_id).any():
            h = dlm.hidden(x, None, fusion=fusion_fn, prefix_len=P)
            pos = torch.arange(lo, hi, device=x.device)[x[0, lo:hi] == dlm.mask_id]
            prob = F.softmax(dlm.head(h[0, pos - 1]).float(), -1)
            conf, cand = prob.max(-1)
            keep = conf >= thr
            if not keep.any():
                keep[conf.argmax()] = True
            x[0, pos[keep]] = cand[keep]
            dlm._last_conf[0, pos[keep] - P] = conf[keep]
            step += 1
            yield x[:, P:].clone(), (pos[keep] - P).tolist(), step
            if max_steps and step >= max_steps:
                return
        if dlm.eos_id in x[0, P:hi].tolist():
            x[0, hi:] = dlm.eos_id
            yield x[:, P:].clone(), [], step
            return


def _decode(dlm, tok, ids: torch.Tensor) -> str:
    ids = ids[0].tolist()
    if dlm.eos_id in ids:
        ids = ids[:ids.index(dlm.eos_id)]
    return tok.decode(ids, skip_special_tokens=True)


@torch.no_grad()
def generate(dlm: DiffusionLM, tok, prompt: str, gen_len: int = 128, thr: float = 0.9, block_len: int = 32,
             use_bart: bool = True, refine_ratio: float = 0.3, return_draft: bool = False):
    """Returns the generated text. With BART fusion loaded and use_bart=True, the lowest-confidence
    `refine_ratio` of the draft is re-masked and re-generated with BART context.
    return_draft=True -> (draft, final)."""
    ids = None
    for ids, _, _ in stream(dlm, tok, prompt, gen_len, thr, block_len):
        pass
    draft = _decode(dlm, tok, ids)
    final = draft
    if use_bart and dlm.bart is not None and draft.strip():
        from .bart_fusion import bart_encode
        bart, btok, fusion = dlm.bart
        n = len(tok(draft, add_special_tokens=False)["input_ids"])
        n = max(1, min(n, ids.shape[1]))
        states, bmask = bart_encode(bart, btok, [draft], ids.device)
        fusion_fn = lambda emb, plen: fusion(emb, states, plen, bart_mask=bmask, resp_len=n)
        low = dlm._last_conf[0, :n].topk(max(1, int(refine_ratio * n)), largest=False).indices
        init = ids.clone()
        init[0, low] = dlm.mask_id
        for out, _, _ in stream(dlm, tok, prompt, thr=thr, block_len=ids.shape[1], fusion_fn=fusion_fn, init=init):
            ids = out
        final = _decode(dlm, tok, ids)
    return (draft, final) if return_draft else final


# >>> dqwen-triton-accel >>>
# Triton acceleration (dqwen/accel.py). Off: load_pretrained(..., fast=False) or env DQWEN_FAST=0.
try:
    from . import accel as _dqwen_accel
except Exception:  # triton unavailable etc. -> plain PyTorch path
    _dqwen_accel = None

_load_pretrained_plain = load_pretrained


def load_pretrained(path, *args, fast=None, **kwargs):
    dlm, tok = _load_pretrained_plain(path, *args, **kwargs)
    if _dqwen_accel is not None:
        _dqwen_accel.maybe_enable(dlm, tok, fast=fast)
    return dlm, tok


load_pretrained.__doc__ = ((_load_pretrained_plain.__doc__ or "").rstrip()
                           + "\n\n    fast: Triton acceleration (None = env DQWEN_FAST, default on).")
# <<< dqwen-triton-accel <<<
