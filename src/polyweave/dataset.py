"""JSONL dataset loading, summary reporting, and annotation template export."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import PolyWeaveRecord
from .utf8_alignment import byte_length, count_multibyte_chars


def load_jsonl_records(path: str | Path) -> list[PolyWeaveRecord]:
    """Load and parse a UTF-8 JSONL file into `PolyWeaveRecord` objects.

    Raises `UnicodeDecodeError`, `json.JSONDecodeError`, or `ValueError` on malformed inputs.
    """
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    text = raw_bytes.decode("utf-8", errors="strict")

    records: list[PolyWeaveRecord] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg})") from exc
        try:
            record = PolyWeaveRecord.from_dict(obj)
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: schema error ({exc})") from exc
        records.append(record)
    return records


def summarize_records(records: list[PolyWeaveRecord]) -> dict[str, Any]:
    """Compute transparent descriptive statistics over a list of PolyWeave records."""
    by_language = Counter(r.language for r in records)
    by_speech_act = Counter(r.speech_act for r in records)
    by_register = Counter(r.register for r in records)
    by_relationship = Counter(r.social_relationship for r in records)
    by_imposition = Counter(r.imposition for r in records)
    by_context = Counter(r.context for r in records)
    by_review_status = Counter(r.native_review_status for r in records)
    by_equiv_status = Counter(r.equivalence_status for r in records)

    total_chars = sum(len(r.text) for r in records)
    total_bytes = sum(byte_length(r.text) for r in records)
    multibyte_records = sum(1 for r in records if count_multibyte_chars(r.text) > 0)
    total_multibyte_chars = sum(count_multibyte_chars(r.text) for r in records)
    total_marker_spans = sum(len(r.pragmatic_annotations.marker_spans) for r in records)

    scenarios = sorted({r.scenario_id for r in records})
    pairs = sorted({r.pair_id for r in records})
    propositions = sorted({r.proposition_id for r in records})
    provisional_count = sum(1 for r in records if r.is_provisional)
    ground_truth_count = sum(1 for r in records if r.is_ground_truth_eligible)

    # Late import to avoid circular dependency while reporting strict pair-level eligibility
    from .validation import evaluate_alignment_eligibility

    pair_verdicts = evaluate_alignment_eligibility(records)
    eligible_pair_count = sum(1 for v in pair_verdicts.values() if v.eligible)

    return {
        "total_records": len(records),
        "unique_scenarios": len(scenarios),
        "unique_pairs": len(pairs),
        "unique_propositions": len(propositions),
        "provisional_records": provisional_count,
        "ground_truth_eligible_records": ground_truth_count,
        "ground_truth_eligible_pairs": eligible_pair_count,
        "is_validated_ground_truth": (
            ground_truth_count == len(records)
            and eligible_pair_count == len(pairs)
            and len(records) > 0
        ),
        "counts": {
            "language": dict(sorted(by_language.items())),
            "speech_act": dict(sorted(by_speech_act.items())),
            "register": dict(sorted(by_register.items())),
            "social_relationship": dict(sorted(by_relationship.items())),
            "imposition": dict(sorted(by_imposition.items())),
            "context": dict(sorted(by_context.items())),
            "native_review_status": dict(sorted(by_review_status.items())),
            "equivalence_status": dict(sorted(by_equiv_status.items())),
        },
        "utf8_stats": {
            "total_unicode_chars": total_chars,
            "total_utf8_bytes": total_bytes,
            "byte_to_char_ratio": round(total_bytes / total_chars, 4) if total_chars else 0.0,
            "records_with_multibyte_utf8": multibyte_records,
            "total_multibyte_chars": total_multibyte_chars,
            "total_marker_spans": total_marker_spans,
        },
    }


ANNOTATION_CSV_COLUMNS: tuple[str, ...] = (
    "annotator_id",
    "record_id",
    "scenario_id",
    "pair_id",
    "proposition_id",
    "language",
    "target_speech_act",
    "target_register",
    "target_social_relationship",
    "target_imposition",
    "target_context",
    "text",
    "propositional_equivalence",
    "speech_act_preservation",
    "naturalness_1_to_5",
    "pragmatic_appropriateness_1_to_5",
    "directness",
    "register_verified",
    "social_relationship_verified",
    "annotation_confidence_1_to_5",
    "notes",
)

ADJUDICATION_CSV_COLUMNS: tuple[str, ...] = (
    "adjudicator_id",
    "record_id",
    "scenario_id",
    "pair_id",
    "language",
    "text",
    "annotator_1_summary",
    "annotator_2_summary",
    "disagreement_fields",
    "final_propositional_equivalence",
    "final_speech_act_preservation",
    "final_naturalness_1_to_5",
    "final_pragmatic_appropriateness_1_to_5",
    "final_directness",
    "final_register_verified",
    "final_social_relationship_verified",
    "final_equivalence_status",
    "promote_to_independently_adjudicated",
    "adjudication_rationale",
)


def export_annotation_templates(
    records: list[PolyWeaveRecord],
    annotation_csv_path: str | Path,
    adjudication_csv_path: str | Path,
) -> None:
    """Export blank native-speaker annotation and adjudication CSV worksheets."""
    ann_path = Path(annotation_csv_path)
    adj_path = Path(adjudication_csv_path)
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    adj_path.parent.mkdir(parents=True, exist_ok=True)

    with ann_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "annotator_id": "",
                    "record_id": r.record_id,
                    "scenario_id": r.scenario_id,
                    "pair_id": r.pair_id,
                    "proposition_id": r.proposition_id,
                    "language": r.language,
                    "target_speech_act": r.speech_act,
                    "target_register": r.register,
                    "target_social_relationship": r.social_relationship,
                    "target_imposition": r.imposition,
                    "target_context": r.context,
                    "text": r.text,
                    "propositional_equivalence": "",
                    "speech_act_preservation": "",
                    "naturalness_1_to_5": "",
                    "pragmatic_appropriateness_1_to_5": "",
                    "directness": "",
                    "register_verified": "",
                    "social_relationship_verified": "",
                    "annotation_confidence_1_to_5": "",
                    "notes": "",
                }
            )

    with adj_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ADJUDICATION_CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "adjudicator_id": "",
                    "record_id": r.record_id,
                    "scenario_id": r.scenario_id,
                    "pair_id": r.pair_id,
                    "language": r.language,
                    "text": r.text,
                    "annotator_1_summary": "",
                    "annotator_2_summary": "",
                    "disagreement_fields": "",
                    "final_propositional_equivalence": "",
                    "final_speech_act_preservation": "",
                    "final_naturalness_1_to_5": "",
                    "final_pragmatic_appropriateness_1_to_5": "",
                    "final_directness": "",
                    "final_register_verified": "",
                    "final_social_relationship_verified": "",
                    "final_equivalence_status": "",
                    "promote_to_independently_adjudicated": "",
                    "adjudication_rationale": "",
                }
            )
