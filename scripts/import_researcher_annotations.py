#!/usr/bin/env python3
"""Validate and import completed researcher annotations into a separate pilot JSONL dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyweave.researcher_annotations import import_researcher_annotations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strictly validate researcher_annotation_template.csv and export pilot JSONL."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "data" / "annotation" / "researcher_annotation_template.csv",
        help="Completed researcher annotation CSV.",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=REPO_ROOT / "data" / "seed" / "id_en_pragmatic_seed.jsonl",
        help="Original provisional seed JSONL (preserved read-only).",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=REPO_ROOT / "data" / "annotation" / "researcher_annotated_pilot.jsonl",
        help="Destination path for imported researcher-annotated JSONL (written only if valid).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=REPO_ROOT / "outputs" / "experiments" / "blt1b_pilot" / "annotation_validation.json",
        help="Destination path for JSON validation report.",
    )
    args = parser.parse_args()

    _, report = import_researcher_annotations(
        csv_path=args.csv,
        seed_jsonl_path=args.seed,
        output_jsonl_path=args.output_jsonl,
    )
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
