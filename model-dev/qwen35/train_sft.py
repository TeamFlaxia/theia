#!/usr/bin/env python3
"""Compute-limited full-parameter SFT for the Qwen3.5-0.8B diffusion prototype.

This is a local prototype trainer, not the final Theia recipe. It trains the
whole model (no LoRA) with Adafactor + activation checkpointing so that it fits
on a single 8 GB GPU. It writes a HF checkpoint, `diffusion_extras.pt`
(rev_gates / mask id / mask embedding) and a JSON training log.

Examples
--------
  python train_sft.py --max-steps 30 --seq-len 192 --out .models/qwen35-sft-30
  python train_sft.py --max-steps 200 --seq-len 192 --lr 5e-5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dqwen.core import DiffusionLM, masked_diffusion_loss, patch_bidirectional, rev_gate_state  # noqa: E402
from dqwen.hub import generate  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"


def build(model_id: str, dtype: str) -> tuple[DiffusionLM, AutoTokenizer]:
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "<|mask|>"})
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.gradient_checkpointing_enable()
    patch_bidirectional(model, deltanet_bidirectional=True)
    dlm = DiffusionLM(
        model,
        mask_id=tokenizer.mask_token_id,
        init_mask_from_token=tokenizer.convert_tokens_to_ids("<|fim_pad|>"),
    )
    dlm.eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return dlm, tokenizer


def encode_row(tokenizer, row: dict, seq_len: int, fmt: str) -> tuple[list[int], list[bool]]:
    """Return (input_ids, response_mask) for one example.

    fmt="alpaca" builds the Qwen chat template and trains only on the response
    (response-only loss). fmt="text" trains on the whole text (TinyStories smoke).
    """
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if fmt == "alpaca" and row.get("output"):
        instruction = (row.get("instruction") or "").strip()
        extra = (row.get("input") or "").strip()
        user = instruction + ("\n\n" + extra if extra else "")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        response_ids = tokenizer(row["output"].strip(), add_special_tokens=False).input_ids + [eos]
        ids = (prompt_ids + response_ids)[:seq_len]
        mask = ([False] * len(prompt_ids) + [True] * len(response_ids))[:seq_len]
        return ids, mask
    ids = tokenizer(row.get("text") or "", add_special_tokens=False).input_ids[:seq_len]
    return ids, [True] * len(ids)


def encode_batch(tokenizer, rows: list[dict], seq_len: int, fmt: str):
    pad = tokenizer.pad_token_id
    ids_list, mask_list = [], []
    for row in rows:
        ids, mask = encode_row(tokenizer, row, seq_len, fmt)
        pad_n = seq_len - len(ids)
        ids_list.append(ids + [pad] * pad_n)
        mask_list.append(mask + [False] * pad_n)
    ids = torch.tensor(ids_list, dtype=torch.long, device="cuda")
    resp = torch.tensor(mask_list, dtype=torch.bool, device="cuda")
    return ids, resp


def eval_loss(dlm, tokenizer, rows, seq_len: int, fmt: str, seed: int = 1234) -> float:
    dlm.eval()
    torch.manual_seed(seed)
    ids, resp = encode_batch(tokenizer, rows, seq_len, fmt)
    with torch.no_grad():
        loss, _ = masked_diffusion_loss(dlm, ids, resp)
    dlm.train()
    return float(loss.detach())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="roneneldan/TinyStories")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-texts", type=int, default=8)
    parser.add_argument("--format", choices=["auto", "alpaca", "text"], default="auto")
    args = parser.parse_args()

    transformers.utils.logging.set_verbosity_error()
    dlm, tokenizer = build(args.model, args.dtype)
    dlm.train()

    stream = load_dataset(args.dataset, split=args.split, streaming=True)
    stream = stream.shuffle(seed=0, buffer_size=1000)
    it = iter(stream)

    fmt = args.format
    if fmt == "auto":
        fmt = "alpaca" if "output" in next(iter(stream)) else "text"
        stream = load_dataset(args.dataset, split=args.split, streaming=True).shuffle(seed=0, buffer_size=1000)
        it = iter(stream)

    def next_rows(n: int) -> list[dict]:
        rows = []
        while len(rows) < n:
            row = next(it)
            text = row.get("text") or row.get("output") or ""
            if len(text) >= 32:
                rows.append(dict(row))
        return rows

    # Fixed validation batch, so before/after numbers are comparable.
    eval_rows = next_rows(args.eval_texts)
    before = eval_loss(dlm, tokenizer, eval_rows, args.seq_len, fmt)

    params = [p for p in dlm.parameters() if p.requires_grad]
    optimizer = transformers.optimization.Adafactor(
        params,
        lr=args.lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )

    log = {
        "model": args.model,
        "mode": "full-parameter-sft",
        "optimizer": "Adafactor",
        "seq_len": args.seq_len,
        "format": fmt,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "eval_loss_before": round(before, 6),
        "steps": [],
    }

    started = time.time()
    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            rows = next_rows(1)
            ids, resp = encode_batch(tokenizer, rows, args.seq_len, fmt)
            loss, _stats = masked_diffusion_loss(dlm, ids, resp)
            (loss / args.grad_accum).backward()
            step_loss += float(loss.detach()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == 1:
            entry = {
                "step": step,
                "train_loss": round(step_loss, 6),
                "elapsed_s": round(time.time() - started, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            }
            log["steps"].append(entry)
            print(json.dumps(entry), flush=True)

    after = eval_loss(dlm, tokenizer, eval_rows, args.seq_len, fmt)
    log["eval_loss_after"] = round(after, 6)
    log["eval_loss_delta"] = round(after - before, 6)

    args.out.mkdir(parents=True, exist_ok=True)
    dlm.lm.save_pretrained(args.out / "model")
    tokenizer.save_pretrained(args.out / "model")
    torch.save(
        {
            "rev_gates": rev_gate_state(dlm.lm),
            "mask_id": int(dlm.mask_id),
            "mask_embed": dlm.mask_embed.detach().cpu(),
        },
        args.out / "diffusion_extras.pt",
    )

    samples = []
    dlm.eval()
    for prompt in (
        "Write one sentence about the sea.",
        "What is the capital of France?",
    ):
        samples.append({"prompt": prompt, "text": generate(dlm, tokenizer, prompt, gen_len=32, thr=0.5, block_len=16, use_bart=False)})
    log["samples"] = samples
    (args.out / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eval_loss_before": before, "eval_loss_after": after, "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
