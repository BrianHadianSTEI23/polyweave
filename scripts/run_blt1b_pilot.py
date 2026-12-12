#!/usr/bin/env python3
"""Reproducible entry point for PolyWeave E1 — Frozen BLT-1B Representational Separation Pilot.

Stages:
  preflight           Run hardware, disk/VRAM/RAM, HF gated-access, and BLT package preflight.
  extract             Stage A: Frozen official Meta BLT-1B inference & representation extraction.
  import-annotations  Stage B: Validate & import completed researcher_annotation_template.csv.
  evaluate            Stage C: Run LOSO C0/C1/C2 comparison on frozen features + researcher labels.
  all                 Run Stage A -> Stage B -> Stage C sequentially, failing closed if prerequisites missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyweave.blt_pilot import (
    extract_blt1b_representations,
    run_e1_representational_pilot,
    run_hardware_and_blt_preflight,
)
from polyweave.dataset import load_jsonl_records
from polyweave.researcher_annotations import import_researcher_annotations


def main() -> int:
    parser = argparse.ArgumentParser(description="PolyWeave E1 — Frozen BLT-1B Pilot Runner")
    parser.add_argument(
        "--stage",
        choices=("preflight", "extract", "import-annotations", "evaluate", "all"),
        default="preflight",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--seed-jsonl",
        type=Path,
        default=REPO_ROOT / "data" / "seed" / "id_en_pragmatic_seed.jsonl",
    )
    parser.add_argument(
        "--annotation-csv",
        type=Path,
        default=REPO_ROOT / "data" / "annotation" / "researcher_annotation_template.csv",
    )
    parser.add_argument(
        "--annotated-jsonl",
        type=Path,
        default=REPO_ROOT / "data" / "annotation" / "researcher_annotated_pilot.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "experiments" / "blt1b_pilot",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--local-blt-dir", type=str, default=None)
    parser.add_argument("--local-entropy-dir", type=str, default=None)
    parser.add_argument("--proj-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = args.out_dir / "inference_benchmark.json"
    feat_path = args.out_dir / "extracted_representations.npz"
    ann_val_path = args.out_dir / "annotation_validation.json"
    exp_res_path = args.out_dir / "experiment_results.json"

    if args.stage == "preflight":
        pf = run_hardware_and_blt_preflight(check_remote_hf=True)
        print(json.dumps(pf, indent=2, ensure_ascii=False))
        return 0

    if args.stage in ("extract", "all"):
        res_a = extract_blt1b_representations(
            dataset_jsonl_path=args.annotated_jsonl if args.annotated_jsonl.exists() else args.seed_jsonl,
            benchmark_out_path=bench_path,
            features_out_path=feat_path,
            device=args.device,
            dtype=args.dtype,
            local_blt_dir=args.local_blt_dir,
            local_entropy_dir=args.local_entropy_dir,
        )
        print(f"[Stage A] status={res_a['status']} saved={bench_path}")
        if args.stage == "extract":
            return 0 if res_a.get("inference_executed") else 2

    if args.stage in ("import-annotations", "all"):
        _, rep_b = import_researcher_annotations(
            csv_path=args.annotation_csv,
            seed_jsonl_path=args.seed_jsonl,
            output_jsonl_path=args.annotated_jsonl,
        )
        ann_val_path.write_text(
            json.dumps(rep_b.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[Stage B] valid={rep_b.valid} pilot_eligible_pairs={rep_b.pilot_alignment_eligible_pairs} "
            f"saved={ann_val_path}"
        )
        if args.stage == "import-annotations":
            return 0 if rep_b.valid else 1
        if not rep_b.valid:
            print("[Stage C] Skipped: researcher annotation CSV is incomplete or invalid.")
            return 1

    if args.stage in ("evaluate", "all"):
        if not args.annotated_jsonl.exists():
            print(
                json.dumps(
                    {
                        "status": "AWAITING_RESEARCHER_ANNOTATIONS",
                        "reason": f"Researcher-annotated JSONL not found at {args.annotated_jsonl}. "
                        "Complete data/annotation/researcher_annotation_template.csv and run Stage B first.",
                    },
                    indent=2,
                )
            )
            return 2
        if not feat_path.exists():
            print(
                json.dumps(
                    {
                        "status": "BLOCKED_MISSING_BLT1B_REPRESENTATIONS",
                        "reason": f"Frozen BLT-1B representations not found at {feat_path}. "
                        "Complete Stage A with official facebook/blt-1b first.",
                    },
                    indent=2,
                )
            )
            return 2

        import numpy as np  # type: ignore

        npz = np.load(feat_path, allow_pickle=False)
        rec_ids = [str(x) for x in npz["record_ids"].tolist()]
        vecs = npz["global_representations"]
        feat_map = {rid: vecs[i] for i, rid in enumerate(rec_ids)}

        records = load_jsonl_records(args.annotated_jsonl)
        res_c = run_e1_representational_pilot(
            records=records,
            features_by_record_id=feat_map,
            proj_dim=args.proj_dim,
            seed=args.seed,
        )
        exp_res_path.write_text(
            json.dumps(res_c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[Stage C] status={res_c['status']} saved={exp_res_path}")
        return 0 if res_c.get("executed") else 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
