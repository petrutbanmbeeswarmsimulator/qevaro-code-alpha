#!/usr/bin/env python3
"""Run inference with the QEVARO base model and a saved LoRA adapter."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_MODEL = "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="Saved LoRA adapter directory")
    parser.add_argument("--prompt", required=True, help="Coding request")
    parser.add_argument("--input", default="", help="Optional context/input")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    try:
        if not args.adapter.is_dir():
            raise RuntimeError(f"Adapter directory does not exist: {args.adapter}")
        if args.max_new_tokens < 1:
            raise RuntimeError("--max-new-tokens must be positive")
        try:
            import torch
            from peft import PeftModel
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise RuntimeError("Inference dependencies are missing. Run: pip install -r requirements.txt") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required to load the configured 4-bit model.")

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=2048, dtype=None, load_in_4bit=True
        )
        model = PeftModel.from_pretrained(model, str(args.adapter))
        FastLanguageModel.for_inference(model)
        content = args.prompt.strip()
        if args.input.strip():
            content += f"\n\nContext/Input:\n{args.input.strip()}"
        messages = [
            {"role": "system", "content": "You are QEVARO Code Alpha, a Romanian-English coding assistant by Petrutban Technologies."},
            {"role": "user", "content": content},
        ]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(input_ids=inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        answer_tokens = generated[0, inputs.shape[-1]:]
        print(tokenizer.decode(answer_tokens, skip_special_tokens=True).strip())
        return 0
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

