#!/usr/bin/env python3
"""Optionally merge a LoRA adapter into a standalone model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("merged_model"))
    parser.add_argument("--yes", action="store_true", help="Acknowledge the memory/storage warning")
    args = parser.parse_args()
    warning = (
        "Merging is optional and can require substantially more system RAM, VRAM, and disk "
        "than QLoRA training. A 7B model may not fit in a free Colab session."
    )
    print(f"WARNING: {warning}", file=sys.stderr)
    if not args.yes:
        print("Stopped. Re-run with --yes after confirming sufficient resources.", file=sys.stderr)
        return 2
    try:
        if not args.adapter.is_dir():
            raise RuntimeError(f"Adapter directory does not exist: {args.adapter}")
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Merge dependencies are missing. Run: pip install -r requirements.txt") from exc

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True
        )
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        model = PeftModel.from_pretrained(model, str(args.adapter))
        merged = model.merge_and_unload()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.output_dir, safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(args.output_dir)
        print(f"Merged model saved to: {args.output_dir}")
        return 0
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
