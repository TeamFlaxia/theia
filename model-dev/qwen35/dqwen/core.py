"""Masked-diffusion adaptation of Qwen3.5 (hybrid Gated-DeltaNet + full attention).

Pieces
------
* patch_bidirectional : full-attention layers -> bidirectional, DeltaNet layers -> forward + reverse scan
                        (reverse path gated by a zero-initialised per-channel gate, so step 0 == original DeltaNet)
* DiffusionLM         : wrapper with a trainable [MASK] embedding, 4D/2D mask dict builder, hidden-state API
* masked_diffusion_loss : LLaDA-style masked-token CE with "shift" (position j is predicted from hidden j-1,
                        which keeps the AR-pretrained lm_head alignment, as in Dream)
* diffusion_generate  : block-wise (semi-AR) confidence-based parallel unmasking
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # class lookup is done lazily so the module imports even on older transformers
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5Attention,
        Qwen3_5GatedDeltaNet,
        Qwen3_5TextModel,
    )
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Qwen3.5 classes not found. Install a recent transformers: pip install -U transformers"
    ) from e


# --------------------------------------------------------------------------------------
# 1. architecture surgery
# --------------------------------------------------------------------------------------
def _patch_deltanet(mod: Qwen3_5GatedDeltaNet, hidden_size: int, bidirectional: bool = True):
    """Make one GatedDeltaNet layer bidirectional.

    out = orig(h) + g * flip(orig(flip(h)))      (out_proj is linear & bias-free, so this equals
                                                   out_proj(core_f + g * core_r) exactly)
    g is a per-channel fp32 parameter initialised to 0.
    """
    if getattr(mod, "_dqwen_patched", False):
        return
    orig_forward = mod.forward
    # The 4-bit model has already been dispatched to CUDA before patching.
    # New parameters otherwise default to CPU and cause device mismatch.
    reference = next(mod.parameters())
    mod.rev_gate = nn.Parameter(torch.zeros(hidden_size, device=reference.device, dtype=torch.float32))
    mod._dqwen_patched = True

    def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
        y = orig_forward(hidden_states, cache_params=None, attention_mask=attention_mask, **dict(kwargs))
        if not bidirectional:
            return y
        h_r = hidden_states.flip(1)
        m_r = attention_mask.flip(1) if attention_mask is not None else None
        y_r = orig_forward(h_r, cache_params=None, attention_mask=m_r, **dict(kwargs)).flip(1)
        # The first device-fix only moved rev_gate; y_r may still differ.
        # Move the reverse output to the forward output's device with autograd intact.
        if not isinstance(y, torch.Tensor) or not isinstance(y_r, torch.Tensor):
            raise TypeError(f"DeltaNet outputs: forward={type(y)!r}, reverse={type(y_r)!r}")
        if y.device != y_r.device:
            print(f"[DeltaNet device] forward={y.device}, reverse={y_r.device}, "
                  f"gate={mod.rev_gate.device}; aligning reverse output")
            y_r = y_r.to(device=y.device, dtype=y.dtype)
        gate = mod.rev_gate.to(device=y.device, dtype=y.dtype)
        try:
            return y + gate * y_r
        except RuntimeError as exc:
            raise RuntimeError(
                f"DeltaNet fusion failed: forward={y.device}/{y.dtype}/{tuple(y.shape)}, "
                f"reverse={y_r.device}/{y_r.dtype}/{tuple(y_r.shape)}, "
                f"gate={gate.device}/{gate.dtype}/{tuple(gate.shape)}; "
                f"source_gate={mod.rev_gate.device}. Original error: {exc}"
            ) from exc

    mod.forward = forward


def patch_bidirectional(model: nn.Module, deltanet_bidirectional: bool = True) -> dict:
    """In-place surgery. Returns simple stats."""
    n_full = n_delta = 0
    text = find_text_model(model)
    hidden = text.config.hidden_size
    for m in text.modules():
        if isinstance(m, Qwen3_5Attention):
            m.is_causal = False
            n_full += 1
        elif isinstance(m, Qwen3_5GatedDeltaNet):
            _patch_deltanet(m, hidden, deltanet_bidirectional)
            n_delta += 1
    return {"full_attention_layers": n_full, "deltanet_layers": n_delta}


def find_text_model(model: nn.Module) -> Qwen3_5TextModel:
    for m in model.modules():
        if isinstance(m, Qwen3_5TextModel):
            return m
    raise ValueError("Qwen3_5TextModel not found inside the given module")


def find_lm_head(model: nn.Module) -> nn.Module:
    for name, m in model.named_modules():
        if name.endswith("lm_head"):
            return m
    raise ValueError("lm_head not found")


def rev_gate_state(model: nn.Module) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith("rev_gate")}


def load_rev_gates(model: nn.Module, state: dict):
    params = dict(model.named_parameters())
    missing = []
    for n, v in state.items():
        # tolerate different peft prefixes by matching on suffix after 'layers.'
        key = n if n in params else next((k for k in params if k.endswith(n.split("layers.", 1)[-1]) and "rev_gate" in k), None)
        if key is None:
            missing.append(n)
            continue
        params[key].data.copy_(v.to(params[key].dtype))
    return missing


# --------------------------------------------------------------------------------------
# 2. wrapper
# --------------------------------------------------------------------------------------
class DiffusionLM(nn.Module):
    """Wraps a (possibly PEFT-wrapped) Qwen3_5ForCausalLM.

    `fusion` (optional) is a callable (embeds, prefix_len) -> embeds that injects extra context
    (e.g. BART states) into the input embeddings of the response region.
    """

    def __init__(self, lm: nn.Module, mask_id: int, init_mask_from_token: Optional[int] = None):
        super().__init__()
        self.lm = lm
        self.mask_id = int(mask_id)
        self.text = find_text_model(lm)
        self.head = find_lm_head(lm)
        hidden = self.text.config.hidden_size
        emb = self.text.embed_tokens.weight
        init = emb[init_mask_from_token if init_mask_from_token is not None else mask_id].detach().float().clone()
        if init.abs().sum() == 0:  # untrained row -> fall back to the mean embedding
            init = emb.detach().float().mean(0)
        self.mask_embed = nn.Parameter(init.to(emb.device))
        self.hidden_size = hidden

    # ---- masks ----------------------------------------------------------------------
    def build_masks(self, attn2d: Optional[torch.Tensor], dtype=torch.bfloat16):
        if attn2d is None:
            return {"full_attention": None, "linear_attention": None}
        a = attn2d.bool()
        full = (a[:, None, :, None] & a[:, None, None, :])  # [B,1,L,L] True = attend
        # a padded query row would be all False -> NaN in sdpa; let pads attend to themselves
        eye = torch.eye(a.shape[1], dtype=torch.bool, device=a.device)[None, None]
        full = full | (~a[:, None, :, None] & eye)
        if getattr(self.text.config, "_attn_implementation", "sdpa") == "eager":
            neg = torch.finfo(dtype).min
            full = torch.zeros(full.shape, dtype=dtype, device=a.device).masked_fill(~full, neg)
        return {"full_attention": full, "linear_attention": a.long()}

    # ---- embeddings -----------------------------------------------------------------
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        e = self.text.embed_tokens(input_ids)
        is_mask = (input_ids == self.mask_id)[..., None]
        return torch.where(is_mask, self.mask_embed.to(e.dtype)[None, None, :], e)

    def hidden(self, input_ids, attn2d=None, fusion: Optional[Callable] = None, prefix_len=None):
        emb = self.embed(input_ids)
        if fusion is not None:
            emb = fusion(emb, prefix_len)
        out = self.text(
            inputs_embeds=emb,
            attention_mask=self.build_masks(attn2d, emb.dtype),
            use_cache=False,
        )
        return out.last_hidden_state

    def logits_at(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)


# --------------------------------------------------------------------------------------
# 3. loss
# --------------------------------------------------------------------------------------
def _chunked_ce(head, hs: torch.Tensor, targets: torch.Tensor, chunk: int = 1024):
    """CE per token without materialising [N, V] logits for all N at once."""
    outs = []
    for i in range(0, hs.shape[0], chunk):
        lg = head(hs[i : i + chunk]).float()
        outs.append(F.cross_entropy(lg, targets[i : i + chunk], reduction="none"))
    return torch.cat(outs) if outs else hs.new_zeros(0)


def masked_diffusion_loss(
    dlm: DiffusionLM,
    input_ids: torch.Tensor,      # [B, L] clean tokens (prompt + response + EOS padding)
    resp_mask: torch.Tensor,      # [B, L] bool, True where the token belongs to the response (may be masked)
    attn2d: Optional[torch.Tensor] = None,
    t_min: float = 0.05,
    weighting: str = "elbo",      # "elbo" -> 1/t (LLaDA/Dream), "uniform" -> 1
    fusion: Optional[Callable] = None,
    prefix_len=None,
    forced_masked: Optional[torch.Tensor] = None,  # if given, mask exactly this set (used for refine-stage training)
    context_ids: Optional[torch.Tensor] = None,    # tokens shown at un-masked positions (draft); targets stay `input_ids`
):
    B, L = input_ids.shape
    dev = input_ids.device
    resp_mask = resp_mask.clone()
    resp_mask[:, 0] = False  # position 0 has no left neighbour to predict it (shift)

    if forced_masked is None:
        t = torch.rand(B, device=dev) * (1 - t_min) + t_min
        masked = (torch.rand(B, L, device=dev) < t[:, None]) & resp_mask
        # guarantee >=1 masked token per row
        none = masked.sum(1) == 0
        if none.any():
            idx = torch.multinomial(resp_mask[none].float() + 1e-9, 1).squeeze(1)
            rows = none.nonzero(as_tuple=True)[0]
            masked[rows, idx] = True
    else:
        masked = forced_masked & resp_mask
        t = masked.sum(1).float() / resp_mask.sum(1).clamp(min=1)
        t = t.clamp(min=t_min)

    base = input_ids if context_ids is None else context_ids
    noisy = torch.where(masked, torch.full_like(input_ids, dlm.mask_id), base)
    h = dlm.hidden(noisy, attn2d, fusion=fusion, prefix_len=prefix_len)

    b_idx, j_idx = masked.nonzero(as_tuple=True)
    hs = h[b_idx, j_idx - 1]
    tgt = input_ids[b_idx, j_idx]
    ce = _chunked_ce(dlm.head, hs, tgt)

    if weighting == "elbo":
        w = 1.0 / t[b_idx]
    else:
        w = torch.ones_like(ce)
    n_resp = resp_mask.sum(1).clamp(min=1).float()
    loss = (w * ce / n_resp[b_idx]).sum() / B

    return loss, {"ce": ce.mean().detach(), "n_masked": int(masked.sum()), "t": t.mean().detach()}


# --------------------------------------------------------------------------------------
# 4. sampler
# --------------------------------------------------------------------------------------
@torch.no_grad()
def diffusion_generate(
    dlm: DiffusionLM,
    prompt_ids: torch.Tensor,           # [1, P]
    gen_len: int = 256,
    steps: int = 64,
    block_len: int = 32,
    temperature: float = 0.0,
    eos_id: Optional[int] = None,
    fusion: Optional[Callable] = None,
    init_response: Optional[torch.Tensor] = None,   # [1, gen_len] tokens; MASK id => to be generated
    return_conf: bool = False,
):
    """Block-wise low-confidence remasking (LLaDA). Returns [1, gen_len] response tokens."""
    assert prompt_ids.shape[0] == 1
    dev = prompt_ids.device
    P = prompt_ids.shape[1]
    if init_response is None:
        resp = torch.full((1, gen_len), dlm.mask_id, dtype=torch.long, device=dev)
    else:
        resp = init_response.clone().to(dev)
        gen_len = resp.shape[1]
    x = torch.cat([prompt_ids, resp], dim=1)
    conf_all = torch.zeros(1, gen_len, device=dev)

    n_blocks = math.ceil(gen_len / block_len)
    steps_per_block = max(1, steps // n_blocks)

    for b in range(n_blocks):
        lo, hi = P + b * block_len, min(P + (b + 1) * block_len, P + gen_len)
        blk_masked0 = (x[0, lo:hi] == dlm.mask_id).sum().item()
        if blk_masked0 == 0:
            continue
        # tokens to commit per step (spread evenly)
        base, rem = divmod(blk_masked0, steps_per_block)
        schedule = [base + (1 if i < rem else 0) for i in range(steps_per_block)]
        for k in schedule:
            if k == 0:
                continue
            h = dlm.hidden(x, None, fusion=fusion, prefix_len=P)
            pos = torch.arange(lo, hi, device=dev)
            still = x[0, lo:hi] == dlm.mask_id
            pos = pos[still]
            if pos.numel() == 0:
                break
            lg = dlm.head(h[0, pos - 1]).float()                      # shift: predict j from j-1
            if temperature > 0:
                g = -torch.log(-torch.log(torch.rand_like(lg).clamp_min(1e-10)).clamp_min(1e-10))
                cand = (lg / temperature + g).argmax(-1)
            else:
                cand = lg.argmax(-1)
            prob = F.softmax(lg, -1).gather(-1, cand[:, None]).squeeze(-1)
            kk = min(k, pos.numel())
            top = prob.topk(kk).indices
            x[0, pos[top]] = cand[top]
            conf_all[0, pos[top] - P] = prob[top]
        if eos_id is not None and (x[0, P : hi] == eos_id).any() and not (x[0, P:hi] == dlm.mask_id).any():
            break
    out = x[:, P:].clone()
    if eos_id is not None:
        hit = (out[0] == eos_id).nonzero(as_tuple=True)[0]
        if hit.numel() > 0:
            out[0, hit[0]:] = eos_id          # everything after the first EOS is padding
    return (out, conf_all) if return_conf else out
