#!/usr/bin/env python3
"""Create tiny Romanian/English coding datasets for a smoke-test training run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TRAIN_ROWS = [
    {"instruction": "Scrie o funcție Python care adună două numere.", "input": "Folosește type hints.", "output": "```python\ndef aduna(a: float, b: float) -> float:\n    return a + b\n```"},
    {"instruction": "Repară eroarea din funcție.", "input": "def par(n):\n    return n % 2 == 1", "output": "Condiția verifica numere impare. Corect:\n```python\ndef par(n: int) -> bool:\n    return n % 2 == 0\n```"},
    {"instruction": "Scrie o funcție care numără cuvintele.", "input": "Primește un șir și returnează un int.", "output": "```python\ndef numara_cuvinte(text: str) -> int:\n    return len(text.split())\n```"},
    {"instruction": "Create a Python list of even numbers from 0 through 10.", "input": "Use a comprehension.", "output": "```python\neven_numbers = [number for number in range(11) if number % 2 == 0]\n```"},
]

EVAL_ROWS = [
    {"instruction": "Scrie o funcție care întoarce maximul dintr-o listă.", "input": "Lista nu este goală.", "output": "```python\ndef maxim(valori: list[int]) -> int:\n    return max(valori)\n```"},
    {"instruction": "Fix the off-by-one error.", "input": "for i in range(1, 5): print(i)  # expected 1..5", "output": "Use an exclusive upper bound of 6:\n```python\nfor i in range(1, 6):\n    print(i)\n```"},
]


def write_jsonl(path: Path, rows: list[dict[str, str]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        print(f"Keeping existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise RuntimeError(f"Could not write {path}: {exc}") from exc
    print(f"Created {path} ({len(rows)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        write_jsonl(args.output_dir / "qevaro_code_train.sample.jsonl", TRAIN_ROWS, args.overwrite)
        write_jsonl(args.output_dir / "qevaro_code_eval.sample.jsonl", EVAL_ROWS, args.overwrite)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
