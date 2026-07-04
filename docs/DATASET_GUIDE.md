# Dataset Guide

## Schema

Store one UTF-8 JSON object per line (`.jsonl`):

```json
{"instruction":"What the assistant should do","input":"Optional context, code, or constraints","output":"The ideal assistant answer"}
```

- `instruction`, `input`, and `output` are required strings.
- `input` may be `""` when no context is needed.
- `output` must contain a non-whitespace answer.
- Newlines inside a JSON string must be escaped as `\n`; use `json.dumps` when generating data.

Validate before training:

```bash
python scripts/validate_dataset.py path/to/train.jsonl path/to/eval.jsonl
```

## Content recommendations

- Mix Romanian and English intentionally and measure each language separately.
- Include generation, explanation, debugging, refactoring, tests, SQL, shell, and security-aware tasks.
- Prefer correct, concise, executable answers. Test code samples automatically where practical.
- Keep evaluation examples out of training data. Deduplicate near-identical prompts and solutions.
- Remove secrets, credentials, personal data, proprietary code, and content you lack permission to use.
- Track source, license, language, topic, and review status outside the three required fields or as extra JSON metadata.

The tokenizer chat template turns each row into a system/user/assistant conversation. `instruction` and non-empty `input` become the user turn; `output` becomes the assistant turn.

## Moving beyond the demo

The included samples are deliberately tiny. For real training, create versioned train/eval/test splits, document provenance, run contamination checks, and perform human review. Start with a small, clean dataset and a short run before scaling.

