#!/usr/bin/env python3
"""Fine-tune QEVARO Code Alpha with QLoRA using Unsloth and TRL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
        with path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except ImportError as exc:
        raise RuntimeError("PyYAML is missing. Run: pip install -r requirements.txt") from exc
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Could not load configuration {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"Configuration must contain a YAML mapping: {path}")
    return config


def resolve_path(value: str, config_path: Path) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = config_path.resolve().parent.parent / candidate
    return repo_candidate


def format_row(row: dict[str, str], tokenizer: Any) -> dict[str, str]:
    user_content = row["instruction"].strip()
    if row["input"].strip():
        user_content += f"\n\nContext/Input:\n{row['input'].strip()}"
    messages = [
        {"role": "system", "content": "You are QEVARO Code Alpha, a Romanian-English coding assistant by Petrutban Technologies."},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": row["output"].strip()},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training_config.yaml"))
    parser.add_argument("--model", help=f"Override base model (default in config: {DEFAULT_MODEL})")
    parser.add_argument("--train-file", type=Path, help="Override training JSONL")
    parser.add_argument("--eval-file", type=Path, help="Override evaluation JSONL")
    parser.add_argument("--output-dir", type=Path, help="Override adapter output directory")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        train_path = args.train_file or resolve_path(config["train_file"], args.config)
        eval_path = args.eval_file or resolve_path(config["eval_file"], args.config)
        output_dir = args.output_dir or resolve_path(config["output_dir"], args.config)
        for path, label in ((train_path, "training"), (eval_path, "evaluation")):
            if not path.is_file():
                raise RuntimeError(f"The {label} dataset was not found: {path}. Run scripts/make_demo_dataset.py or update the config.")

        try:
            import torch
            from datasets import load_dataset
            from transformers import TrainingArguments
            from trl import SFTTrainer
            from unsloth import FastLanguageModel, is_bfloat16_supported
        except ImportError as exc:
            raise RuntimeError("Training dependencies are missing. Run: pip install -r requirements.txt") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this QLoRA configuration. Use a Colab GPU runtime or a CUDA machine.")

        model_name = args.model or config.get("base_model", DEFAULT_MODEL)
        max_seq_length = int(config.get("max_seq_length", 2048))
        print(f"Loading 4-bit model: {model_name}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=bool(config.get("load_in_4bit", True)),
        )

        lora = config.get("lora", {})
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(lora.get("r", 16)),
            target_modules=lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            lora_alpha=int(lora.get("lora_alpha", 16)),
            lora_dropout=float(lora.get("lora_dropout", 0)),
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=int(config.get("training", {}).get("seed", 3407)),
            use_rslora=False,
            loftq_config=None,
        )

        datasets = load_dataset("json", data_files={"train": str(train_path), "eval": str(eval_path)})
        datasets = datasets.map(lambda row: format_row(row, tokenizer), remove_columns=datasets["train"].column_names)
        training = config.get("training", {})
        common_args = dict(
            output_dir=str(output_dir),
            per_device_train_batch_size=int(training.get("per_device_train_batch_size", 2)),
            per_device_eval_batch_size=int(training.get("per_device_eval_batch_size", 2)),
            gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", 4)),
            learning_rate=float(training.get("learning_rate", 2e-4)),
            num_train_epochs=float(training.get("num_train_epochs", 1)),
            warmup_ratio=float(training.get("warmup_ratio", 0.03)),
            logging_steps=int(training.get("logging_steps", 5)),
            save_steps=int(training.get("save_steps", 50)),
            eval_steps=int(training.get("eval_steps", 50)),
            save_strategy="steps",
            eval_strategy="steps",
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=int(training.get("seed", 3407)),
            report_to="none",
        )

        # TRL's constructor changed across releases; prefer SFTConfig and retain a fallback.
        try:
            from trl import SFTConfig
            trainer = SFTTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=datasets["train"],
                eval_dataset=datasets["eval"],
                dataset_text_field="text",
                args=SFTConfig(max_seq_length=max_seq_length, packing=False, **common_args),
            )
        except (ImportError, TypeError):
            legacy_args = dict(common_args)
            legacy_args["evaluation_strategy"] = legacy_args.pop("eval_strategy")
            trainer = SFTTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=datasets["train"],
                eval_dataset=datasets["eval"],
                dataset_text_field="text",
                max_seq_length=max_seq_length,
                packing=False,
                args=TrainingArguments(**legacy_args),
            )

        print("Starting QLoRA training...")
        trainer.train()
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        print(f"LoRA adapter saved to: {output_dir}")
        return 0
    except (KeyError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

