# Training Guide

## Recommended path: Colab

1. Open `notebooks/qevaro_code_alpha_colab.ipynb` in Colab.
2. Enable a GPU runtime and run the GPU check.
3. Mount Drive. The notebook creates `/content/drive/MyDrive/qevaro/`.
4. Run dependency installation, then restart the runtime only if Colab reports that it is required.
5. Point `TRAIN_FILE` and `EVAL_FILE` at your JSONL files. Demo files are created only when those paths are missing.
6. Validate, load the 4-bit model, attach LoRA adapters, train, and save.
7. Run the inference cell as a smoke test.

The adapter is small compared with a merged model and is the preferred training artifact. Copying it to Drive makes it survive runtime resets.

## Defaults

The project uses sequence length 2048, LoRA rank/alpha 16, batch size 2 with four accumulation steps, learning rate `2e-4`, and one epoch. Save and evaluation steps are both 50. These are pipeline defaults, not universally optimal hyperparameters.

If the 7B model does not fit, change the model name to `unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit`. If memory is still tight, reduce sequence length or batch size before changing gradient accumulation.

## CLI and troubleshooting

Run from the repository root:

```bash
python scripts/train_lora.py --config configs/training_config.yaml
```

- **No CUDA GPU:** use Colab with a GPU runtime or a CUDA-capable machine.
- **Out of memory:** choose the 1.5B model, reduce `max_seq_length`, or set batch size to 1.
- **Dependency conflict:** start a fresh runtime, upgrade `pip`, and reinstall requirements. For repeatable releases, record and pin the exact tested package versions.
- **Invalid JSON:** run the validator and fix the first reported lines.
- **Unexpected model access error:** check the model card and authenticate interactively if upstream access rules require it; never hardcode credentials.

Evaluate more than training loss: use held-out executable tasks, language-specific suites, security tests, and human review. Keep the untouched test set sealed until final comparisons.

