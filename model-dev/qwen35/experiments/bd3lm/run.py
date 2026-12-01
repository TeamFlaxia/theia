#!/usr/bin/env python3
"""MDLM vs BD3LM smoke run for Qwen3.5-0.8B on one 8 GB GPU.

One script, two modes, identical data / seed / optimiser / step count:

  --mode mdlm   : the existing prototype (global bidirectional GDN + full attention)
  --mode bd3lm  : block=32, block-causal full attention, block-wise reverse GDN

Measured and written to artifacts/:
  * eval loss before -> after on a fixed eval batch with a *fixed* mask
  * train loss per step, seconds/step
  * peak CUDA allocated / reserved
  * generation samples (block=32, thr=0.5)
  * rev_gate statistics after training

Examples
--------
  CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python run.py --mode mdlm  --steps 30 --seq-len 192 --grad-accum 4
  CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python run.py --mode bd3lm --steps 30 --seq-len 192 --grad-accum 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bd3lm_core import (  # noqa: E402
    BlockDiffusionLM,
    bd3lm_generate,
    bd3lm_loss,
    patch_blockwise_bidirectional,
    rev_gate_state,
)
from dqwen.core import (  # noqa: E402
    DiffusionLM,
    masked_diffusion_loss,
    patch_bidirectional,
    rev_gate_state as mdlm_rev_gate_state,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"
PROMPTS = (
    "Write one sentence about the sea.",
    "What is the capital of France?",
    "Explain why the sky is blue in one sentence.",
)


# --------------------------------------------------------------------------- data
def load_rows(dataset: str, split: str, n: int, cache: Path | None, seed: int = 0) -> list[dict]:
    """Deterministic first-n rows (optionally snapshotted so both modes see exactly the same text)."""
    rows = []
    if cache is not None and cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
        if len(rows) >= n:
            return rows[:n]
    stream = load_dataset(dataset, split=split, streaming=True).shuffle(seed=seed, buffer_size=1000)
    rows = []
    for row in stream:
        text = row.get("text") or row.get("output") or ""
        if len(text) >= 32:
            rows.append({"text": text})
        if len(rows) >= n:
            break
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows[:n]


def encode_batch(tokenizer, rows, seq_len: int):
    pad = tokenizer.pad_token_id
    ids_list = [tokenizer(r.get("text") or "", add_special_tokens=False).input_ids[:seq_len] for r in rows]
    ids_list = [x + [pad] * (seq_len - len(x)) for x in ids_list]
    ids = torch.tensor(ids_list, dtype=torch.long, device="cuda")
    resp = ids != pad  # response-only is not used here: whole-text smoke (TinyStories)
    return ids, resp


# --------------------------------------------------------------------------- build
def build(model_id: str, mode: str, block_size: int, dtype: str, reverse: bool = True):
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "<|mask|>"})
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch_dtype, device_map={"": 0}, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    mask_id = tokenizer.mask_token_id
    init_from = tokenizer.convert_tokens_to_ids("<|fim_pad|>")
    if mode == "bd3lm":
        stats = patch_blockwise_bidirectional(model, block_size=block_size, reverse=reverse)
        dlm = BlockDiffusionLM(model, mask_id=mask_id, block_size=block_size, init_mask_from_token=init_from)
    else:
        stats = patch_bidirectional(model, deltanet_bidirectional=True)
        dlm = DiffusionLM(model, mask_id=mask_id, init_mask_from_token=init_from)
    dlm.eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stats.update(mask_id=mask_id, fim_pad_id=init_from,
                 params_b=sum(p.numel() for p in dlm.parameters()) / 1e9)
    return dlm, tokenizer, stats


def loss_fn(mode: str, dlm, ids, resp, forced):
    if mode == "bd3lm":
        return bd3lm_loss(dlm, ids, resp, forced_masked=forced)
    return masked_diffusion_loss(dlm, ids, resp, forced_masked=forced)


def generate(mode: str, dlm, tokenizer, prompt: str, gen_len: int, block: int, thr: float):
    """Same threshold sampler for both modes (only the attention mask differs).

    ``bd3lm_generate`` only needs ``dlm.hidden`` + ``dlm.head``; for the MDLM
    model ``build_masks`` returns None, so the decoding loop is identical.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    p = torch.tensor([tokenizer(text, add_special_tokens=False).input_ids], device="cuda")
    t0 = time.time()
    out, st = bd3lm_generate(dlm, p, gen_len=gen_len, block_size=block, thr=thr,
                             eos_id=dlm.eos_id, trace=False)
    dt = time.time() - t0
    ids = out[0].tolist()
    if dlm.eos_id in ids:
        ids = ids[: ids.index(dlm.eos_id)]
    return {
        "prompt": prompt,
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "seconds": round(dt, 3),
        "steps": st["steps"],
        "tokens_per_s": round(len(ids) / max(dt, 1e-9), 2),
    }


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mdlm", "bd3lm"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dataset", default="roneneldan/TinyStories")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--eval-rows", type=int, default=8)
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--warmup-steps", type=int, default=1, help="steps excluded from s/step mean")
    ap.add_argument("--bench-only", action="store_true", help="forward/backward only, no optimizer step")
    ap.add_argument("--no-reverse", action="store_true", help="ablation: keep block-causal attention but drop the block reverse GDN scan")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    transformers.utils.logging.set_verbosity_error()
    tag = f"{args.mode}{'-norev' if args.no_reverse else ''}-seq{args.seq_len}-b{args.block_size}-s{args.steps}"
    out_path = args.out or (HERE / "artifacts" / f"{tag}.json")

    snap = HERE / "artifacts" / f"data-{args.dataset.replace('/', '_')}-{args.split}.json"
    rows = load_rows(args.dataset, args.split, args.eval_rows + args.steps * args.grad_accum + 8, snap)
    dlm, tokenizer, stats = build(args.model, args.mode, args.block_size, args.dtype, reverse=not args.no_reverse)
    dlm.train()

    eval_rows = rows[: args.eval_rows]
    train_rows = rows[args.eval_rows:]
    ids, resp = encode_batch(tokenizer, eval_rows, args.seq_len)
    g = torch.Generator(device="cpu").manual_seed(1234)
    forced = (torch.rand(ids.shape, generator=g) < 0.5).to("cuda") & resp

    def eval_loss():
        dlm.eval()
        with torch.no_grad():
            loss, st = loss_fn(args.mode, dlm, ids, resp, forced)
        dlm.train()
        return float(loss), {k: float(v) for k, v in st.items() if torch.is_tensor(v)}

    before, before_st = eval_loss()

    params = [p for p in dlm.parameters() if p.requires_grad]
    opt = transformers.optimization.Adafactor(
        params, lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    log = {
        "mode": args.mode,
        "model": args.model,
        "dtype": args.dtype,
        "block_size": args.block_size,
        "seq_len": args.seq_len,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "effective_batch": args.grad_accum,
        "lr": args.lr,
        "dataset": args.dataset,
        "split": args.split,
        "surgery": stats,
        "eval_loss_before": round(before, 6),
        "eval_ce_before": round(before_st.get("ce", float("nan")), 6),
        "train": [],
    }

    t_start = time.time()
    step_times = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        t0 = time.time()
        for k in range(args.grad_accum):
            r = train_rows[(step - 1) * args.grad_accum + k: (step - 1) * args.grad_accum + k + 1]
            ids_t, resp_t = encode_batch(tokenizer, r, args.seq_len)
            loss, _ = loss_fn(args.mode, dlm, ids_t, resp_t, None)
            (loss / args.grad_accum).backward()
            step_loss += float(loss.detach()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not args.bench_only:
            # Adafactor's un-factored update for the tied embedding allocates a
            # ~1 GB fp32 temporary; release cached blocks first so an 8 GB card
            # is not pushed over the edge by fragmentation.
            torch.cuda.empty_cache()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        step_times.append(dt)
        entry = {
            "step": step,
            "train_loss": round(step_loss, 6),
            "step_s": round(dt, 3),
            "elapsed_s": round(time.time() - t_start, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        }
        log["train"].append(entry)
        print(json.dumps(entry), flush=True)

    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9
    steady = step_times[args.warmup_steps:] or step_times
    log["peak_gb_allocated"] = round(peak_alloc, 3)
    log["peak_gb_reserved"] = round(peak_reserved, 3)
    log["mean_step_s"] = round(sum(steady) / len(steady), 3) if steady else None
    log["min_step_s"] = round(min(steady), 3) if steady else None
    log["total_train_s"] = round(time.time() - t_start, 2)

    after, after_st = eval_loss()
    log["eval_loss_after"] = round(after, 6)
    log["eval_loss_delta"] = round(after - before, 6)
    log["eval_ce_after"] = round(after_st.get("ce", float("nan")), 6)

    rg = rev_gate_state(dlm.lm) if args.mode == "bd3lm" else mdlm_rev_gate_state(dlm.lm)
    flat = torch.cat([v.reshape(-1) for v in rg.values()]) if rg else torch.zeros(1)
    log["rev_gate"] = {
        "tensors": len(rg),
        "mean_abs": round(float(flat.abs().mean()), 6),
        "max_abs": round(float(flat.abs().max()), 6),
        "frac_nonzero": round(float((flat.abs() > 1e-8).float().mean()), 4),
    }
    torch.save({k: v for k, v in rg.items()}, out_path.with_suffix(".rev_gates.pt"))

    dlm.eval()
    samples = [generate(args.mode, dlm, tokenizer, p, args.gen_len, args.block_size, args.thr) for p in PROMPTS]
    log["generation"] = {"gen_len": args.gen_len, "block": args.block_size, "thr": args.thr, "samples": samples}
    log["generation_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: log[k] for k in (
        "mode", "eval_loss_before", "eval_loss_after", "eval_loss_delta",
        "peak_gb_allocated", "peak_gb_reserved", "mean_step_s", "total_train_s")}, indent=2), flush=True)
    print(json.dumps({"rev_gate": log["rev_gate"], "out": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
