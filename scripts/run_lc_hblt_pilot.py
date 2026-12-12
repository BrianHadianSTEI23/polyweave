#!/usr/bin/env python3
"""Run Experiment E2: Minimal Trainable LC-HBLT Proof-of-Concept & Baselines (CPU).

Reuses the existing researcher-annotated pilot dataset and saved E1 reference JSON
without modifying any E1 artifacts or reloading BLT-1B.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from polyweave.lc_hblt import LCHBLTConfig, run_e2_lc_hblt_pilot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PolyWeave Experiment E2 (LC-HBLT CPU proof-of-concept).")
    parser.add_argument(
        "--annotated-jsonl",
        type=Path,
        default=ROOT / "data" / "annotation" / "researcher_annotated_pilot.jsonl",
    )
    parser.add_argument(
        "--e1-results",
        type=Path,
        default=ROOT / "outputs" / "experiments" / "blt1b_pilot" / "experiment_results.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "experiments" / "lc_hblt_pilot",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    cfg = LCHBLTConfig(seed=args.seed, epochs=args.epochs)
    result = run_e2_lc_hblt_pilot(
        annotated_jsonl_path=args.annotated_jsonl,
        cfg=cfg,
        e1_results_path=args.e1_results,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "experiment_results.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[E2] status={result['status']} saved={out_json}")
    for name, m in result["models"].items():
        ret = m["propositional_retrieval_oof"]
        pred = m["held_out_prediction_oof"]
        prag = m["pragmatic_preservation_oof"]
        print(
            f"  {name:20s} | params={m['parameter_count']:6d} | "
            f"bpb={pred['mean_bits_per_byte']:.3f} | "
            f"R@1={ret['recall_at_1']:.4f} MRR={ret['mrr']:.4f} | "
            f"dir={prag['directness']['accuracy']:.4f} "
            f"reg={prag['register_verified']['accuracy']:.4f} "
            f"soc={prag['social_relationship_verified']['accuracy']:.4f} "
            f"({m['wall_seconds']:.2f}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
