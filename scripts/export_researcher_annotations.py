#!/usr/bin/env python3
"""Export the 1-row-per-pair researcher annotation template CSV from the provisional seed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyweave.researcher_annotations import export_researcher_annotation_csv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export data/annotation/researcher_annotation_template.csv from seed JSONL."
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=REPO_ROOT / "data" / "seed" / "id_en_pragmatic_seed.jsonl",
        help="Input provisional seed JSONL (read-only).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "annotation" / "researcher_annotation_template.csv",
        help="Destination researcher annotation CSV template.",
    )
    args = parser.parse_args()
    n_rows = export_researcher_annotation_csv(args.seed, args.output)
    print(f"Exported {n_rows} Indonesian-English pairs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
