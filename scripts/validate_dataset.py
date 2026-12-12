#!/usr/bin/env python3
"""CLI validator for PolyWeave JSONL datasets (CPU-only, Python standard library)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyweave.dataset import load_jsonl_records
from polyweave.splitting import assign_grouped_splits
from polyweave.validation import validate_dataset_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a PolyWeave JSONL dataset.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "data" / "seed" / "id_en_pragmatic_seed.jsonl",
        help="Path to the JSONL dataset file.",
    )
    parser.add_argument(
        "--check-splits",
        action="store_true",
        help="Also generate scenario-grouped splits and verify zero leakage.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split verification.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the JSON validation report.",
    )
    args = parser.parse_args()

    split_assignments = None
    if args.check_splits:
        try:
            records = load_jsonl_records(args.dataset)
            split_assignments = assign_grouped_splits(records, seed=args.seed)
        except Exception as exc:
            print(f"ERROR during split generation: {exc}", file=sys.stderr)
            return 1

    report = validate_dataset_file(args.dataset, split_assignments=split_assignments)
    payload = report.to_dict()
    payload["dataset"] = str(args.dataset)
    payload["splits_checked"] = bool(args.check_splits)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
