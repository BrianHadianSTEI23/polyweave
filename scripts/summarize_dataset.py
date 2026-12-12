#!/usr/bin/env python3
"""CLI summary and annotation-template exporter for PolyWeave datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyweave.dataset import (
    export_annotation_templates,
    load_jsonl_records,
    summarize_records,
)
from polyweave.splitting import assign_grouped_splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize a PolyWeave JSONL dataset.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "data" / "seed" / "id_en_pragmatic_seed.jsonl",
        help="Path to the JSONL dataset file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for grouped split preview.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save summary JSON.",
    )
    parser.add_argument(
        "--export-templates",
        action="store_true",
        help="Export blank human annotation and adjudication CSV templates.",
    )
    args = parser.parse_args()

    records = load_jsonl_records(args.dataset)
    summary = summarize_records(records)
    splits = assign_grouped_splits(records, seed=args.seed)
    split_counts: dict[str, int] = {}
    for split_name in splits.values():
        split_counts[split_name] = split_counts.get(split_name, 0) + 1
    summary["grouped_split_preview"] = {
        "seed": args.seed,
        "counts_by_record": dict(sorted(split_counts.items())),
    }

    if args.export_templates:
        export_annotation_templates(
            records,
            REPO_ROOT / "data" / "annotations" / "pragmatic_annotation_template.csv",
            REPO_ROOT / "data" / "annotations" / "adjudication_template.csv",
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
