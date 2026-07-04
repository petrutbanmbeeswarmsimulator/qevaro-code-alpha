#!/usr/bin/env python3
"""Validate QEVARO instruction datasets stored as JSON Lines."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = ("instruction", "input", "output")


def validate_file(path: Path, max_examples: int = 5) -> bool:
    """Print a validation report and return True when the file is valid."""
    if not path.exists():
        print(f"ERROR: Dataset file does not exist: {path}", file=sys.stderr)
        return False
    if not path.is_file():
        print(f"ERROR: Dataset path is not a file: {path}", file=sys.stderr)
        return False

    total = 0
    valid = 0
    problems: Counter[str] = Counter()
    examples: list[str] = []

    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                total += 1
                line = raw_line.strip()
                row_errors: list[str] = []
                if not line:
                    problems["blank line"] += 1
                    row_errors.append("blank line")
                else:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        problems["invalid JSON"] += 1
                        row_errors.append(f"invalid JSON ({exc.msg}, column {exc.colno})")
                    else:
                        if not isinstance(row, dict):
                            problems["row is not an object"] += 1
                            row_errors.append("top-level value must be a JSON object")
                        else:
                            missing = [field for field in REQUIRED_FIELDS if field not in row]
                            for field in missing:
                                problems[f"missing field: {field}"] += 1
                            if missing:
                                row_errors.append(f"missing field(s): {', '.join(missing)}")

                            non_strings = [
                                field for field in REQUIRED_FIELDS
                                if field in row and not isinstance(row[field], str)
                            ]
                            for field in non_strings:
                                problems[f"non-string field: {field}"] += 1
                            if non_strings:
                                row_errors.append(f"field(s) must be strings: {', '.join(non_strings)}")

                            if isinstance(row.get("output"), str) and not row["output"].strip():
                                problems["empty output"] += 1
                                row_errors.append("output must not be empty")

                if row_errors:
                    if len(examples) < max_examples:
                        examples.append(f"  line {line_number}: {'; '.join(row_errors)}")
                else:
                    valid += 1
    except (OSError, UnicodeError) as exc:
        print(f"ERROR: Could not read {path}: {exc}", file=sys.stderr)
        return False

    print(f"Dataset: {path}")
    print(f"Total rows: {total}")
    print(f"Valid rows: {valid}")
    print(f"Problem rows: {total - valid}")
    if total == 0:
        problems["empty file"] += 1
    if problems:
        print("Common problems:")
        for problem, count in problems.most_common():
            print(f"  - {problem}: {count}")
        if examples:
            print("Examples:")
            print("\n".join(examples))
        return False
    print("OK: Dataset is valid.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="One or more JSONL files")
    parser.add_argument("--max-examples", type=int, default=5, help="Maximum detailed errors per file")
    args = parser.parse_args()
    if args.max_examples < 0:
        parser.error("--max-examples must be zero or greater")
    return 0 if all(validate_file(path, args.max_examples) for path in args.files) else 1


if __name__ == "__main__":
    raise SystemExit(main())

