# QEVARO Code Alpha

QEVARO Code Alpha is an early Romanian-English coding assistant project by **Petrutban Technologies**. It fine-tunes an existing open-weight coding model with QLoRA; it is **not trained from scratch**. The main entry point is the Google Colab notebook.

Default base model: `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit`  
Official upstream reference: `Qwen/Qwen2.5-Coder-7B-Instruct`

## Quick start in Google Colab

1. Upload this repository to Google Drive, for example at `MyDrive/qevaro/qevaro-code-alpha`, or put it on GitHub.
2. Open `notebooks/qevaro_code_alpha_colab.ipynb` in [Google Colab](https://colab.research.google.com/). From GitHub, use **File → Open notebook → GitHub** and paste the repository URL.
3. Select **Runtime → Change runtime type → T4 GPU** (or a stronger GPU).
4. Run cells from top to bottom. The notebook mounts Drive, installs packages, creates demo data when missing, validates it, trains, saves the adapter to Drive, and tests it.

The notebook uses `/content/drive/MyDrive/qevaro/` for persistent files. No Hugging Face token is embedded. If a future model is gated, authenticate interactively or via a Colab secret; never commit a token.

## Local setup

Python 3.10+ and an NVIDIA CUDA GPU are recommended for training/inference.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create or validate smoke-test data:

```bash
python scripts/make_demo_dataset.py
python scripts/validate_dataset.py datasets/qevaro_code_train.sample.jsonl datasets/qevaro_code_eval.sample.jsonl
```

## Prepare your dataset

Use UTF-8 JSONL: one JSON object per line with exactly the training content fields below (extra metadata is tolerated).

```json
{"instruction":"Scrie o funcție Python...","input":"Cerințe opționale...","output":"Răspunsul corect..."}
```

All three fields must exist and be strings. `input` may be empty; `output` may not. Put real files in Drive or under `datasets/`, then update paths in the notebook or `configs/training_config.yaml`. See [DATASET_GUIDE.md](docs/DATASET_GUIDE.md).

## Train from the CLI

```bash
python scripts/train_lora.py --config configs/training_config.yaml
```

For a smaller free-Colab fallback, change `base_model` to:

```text
unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit
```

The default adapter is written to `outputs/qevaro-code-alpha-lora`. Adjust batch size, sequence length, epochs, and LoRA settings in the YAML file.

## Run inference

```bash
python scripts/infer_lora.py \
  --adapter outputs/qevaro-code-alpha-lora \
  --prompt "Scrie o funcție Python pentru Fibonacci cu type hints."
```

Merging is optional and much more memory-intensive:

```bash
python scripts/merge_lora.py --adapter outputs/qevaro-code-alpha-lora --output-dir merged_model --yes
```

## Limitations

- Sample data only proves the pipeline; it cannot produce a capable model.
- A 7B model may exceed free Colab memory depending on current runtime availability and library versions. Use the 1.5B fallback when needed.
- Outputs can be incorrect, insecure, or fabricated. Review and test generated code; do not use it as an autonomous production authority.
- Dataset quality, licensing, privacy, deduplication, and evaluation remain the operator's responsibility.
- Package APIs and Colab images change. The code includes compatibility handling, but periodically test and pin a known-good environment for releases.

## License and compliance

No project license is granted by this README. Add a project `LICENSE` only after Petrutban Technologies selects its terms. The base model and every dependency keep their own licenses. Before distributing adapters, merged weights, or a service, review and preserve upstream license and notice requirements; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Do not include secrets, private code, personal data, or training examples without appropriate rights.

Further reading: [Training guide](docs/TRAINING_GUIDE.md) · [Roadmap](docs/ROADMAP.md)

