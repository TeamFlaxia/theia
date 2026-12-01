#!/usr/bin/env python3
"""Qwen3.5-0.8B masked-diffusion prototype.

This is the local prototype used while the Theia model is rebuilt from
Qwen3.5-0.8B-Base. It is **not** a production model and it is not the
`qwen3-dllm` GGUF used by the browser runtime yet.

What it does
------------
1. Load Qwen3.5-0.8B-Base (text path) with transformers.
2. Make the model bidirectional:
   - full-attention layers: causal mask removed;
   - GatedDeltaNet layers: forward + reverse scan with a zero-initialised
     per-channel gate (so step 0 equals the original causal GDN).
3. Add a `<|mask|>` token and initialise its embedding from `<|fim_pad|>`.
4. Run block-wise confidence-based masked-diffusion generation and report
   latency, steps, tokens and peak CUDA memory.

Usage
-----
  python proto_generate.py --prompt "Write one sentence about the sea."
  python proto_generate.py --prompt-file prompts.txt --gen-len 64 --thr 0.9

Output is JSON on stdout (plus the generated text).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dqwen.core import DiffusionLM, load_rev_gates, patch_bidirectional  # noqa: E402
from dqwen.hub import stream  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B-Base"
DEFAULT_PROMPTS = [
    "Write one sentence about the sea.",
    "Explain why the sky is blue in one sentence.",
    "What is the capital of France?",
]


def build(model_id: str, device: str, dtype: str, checkpoint: Path | None = None) -> tuple[DiffusionLM, AutoTokenizer, dict]:
    torch_dtype = getattr(torch, dtype)
    source = str(checkpoint / "model") if checkpoint else model_id
    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "<|mask|>"})
    fim_pad_id = tokenizer.convert_tokens_to_ids("<|fim_pad|>")

    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch_dtype,
        device_map={"": device},
        attn_implementation="sdpa",
    ).eval()
    stats = patch_bidirectional(model, deltanet_bidirectional=True)
    mask_id = tokenizer.mask_token_id
    extras = None
    if checkpoint:
        extras = torch.load(checkpoint / "diffusion_extras.pt", map_location="cpu", weights_only=False)
        mask_id = int(extras["mask_id"])
        missing = load_rev_gates(model, extras["rev_gates"])
        if missing:
            raise RuntimeError(f"rev_gate keys not matched: {missing[:3]}")
    dlm = DiffusionLM(
        model,
        mask_id=mask_id,
        init_mask_from_token=fim_pad_id,
    ).eval()
    if extras is not None and extras.get("mask_embed") is not None:
        dlm.mask_embed.data.copy_(extras["mask_embed"].to(dlm.mask_embed.device, dlm.mask_embed.dtype))
    dlm.eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stats["mask_id"] = int(mask_id)
    stats["fim_pad_id"] = int(fim_pad_id)
    stats["checkpoint"] = str(checkpoint) if checkpoint else None
    stats["params_b"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    return dlm, tokenizer, stats


@torch.no_grad()
def run_one(dlm: DiffusionLM, tokenizer, prompt: str, gen_len: int, thr: float, block_len: int, max_steps: int) -> dict:
    start = time.perf_counter()
    ids = None
    steps = 0
    for ids, _newly, steps in stream(
        dlm,
        tokenizer,
        prompt,
        gen_len=gen_len,
        thr=thr,
        block_len=block_len,
        max_steps=max_steps,
    ):
        pass
    elapsed = time.perf_counter() - start
    text = tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)
    return {
        "prompt": prompt,
        "text": text,
        "gen_len": gen_len,
        "steps": steps,
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(gen_len / elapsed, 2) if elapsed else None,
        "seconds_per_step": round(elapsed / steps, 4) if steps else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--thr", type=float, default=0.5)
    parser.add_argument("--block-len", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="directory produced by train_sft.py (contains model/ and diffusion_extras.pt)")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--warmup", action="store_true", help="run one untimed warmup prompt")
    args = parser.parse_args()

    prompts = list(args.prompt or [])
    if args.prompt_file:
        prompts.extend(
            line.strip() for line in args.prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    if not prompts:
        prompts = DEFAULT_PROMPTS

    dlm, tokenizer, stats = build(args.model, args.device, args.dtype, args.checkpoint)
    if args.warmup:
        run_one(dlm, tokenizer, prompts[0], 8, args.thr, args.block_len, 16)

    results = []
    for prompt in prompts:
        results.append(
            run_one(dlm, tokenizer, prompt, args.gen_len, args.thr, args.block_len, args.max_steps)
        )

    if torch.cuda.is_available():
        stats["peak_cuda_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

    payload = {
        "model": args.model,
        "mode": "masked-diffusion",
        "dtype": args.dtype,
        "device": args.device,
        "gen_len": args.gen_len,
        "thr": args.thr,
        "block_len": args.block_len,
        "stats": stats,
        "results": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
