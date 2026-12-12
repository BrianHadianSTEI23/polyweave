"""Researcher pair-level annotation CSV export, strict validation, and JSONL import.

Preserves the original 24-record synthetic seed dataset verbatim and imports
completed single-researcher annotations as `native_review_status='human_reviewed_single'`
(NEVER `independently_adjudicated`). Never silently repairs invalid labels.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dataset import load_jsonl_records
from .schema import (
    ALLOWED_DIRECTNESS,
    ALLOWED_REGISTERS,
    ALLOWED_SOCIAL_RELATIONSHIPS,
    ALLOWED_SPEECH_ACT_PRESERVATION,
    MarkerSpan,
    PolyWeaveRecord,
    PragmaticAnnotations,
)
from .utf8_alignment import find_substring_span, verify_marker_span
from .validation import (
    check_researcher_pilot_alignment_eligibility,
    get_eligible_alignment_pairs,
    get_researcher_pilot_alignment_pairs,
    validate_records,
)

ALLOWED_PAIR_EQUIVALENCE_INPUT: frozenset[str] = frozenset(
    {"exact", "partial", "non_equivalent", "uncertain"}
)
ALLOWED_ACCEPTABILITY: frozenset[str] = frozenset({"acceptable", "needs_revision", "unacceptable"})

RESEARCHER_CSV_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "scenario_id",
    "proposition_id",
    "target_speech_act",
    "target_register",
    "target_social_relationship",
    "target_imposition",
    "target_context",
    "id_record_id",
    "id_original_text",
    "en_record_id",
    "en_original_text",
    "pair_propositional_equivalence",
    "id_text_acceptability",
    "id_corrected_text",
    "en_text_acceptability",
    "en_corrected_text",
    "id_speech_act_preservation",
    "en_speech_act_preservation",
    "id_naturalness_1_to_5",
    "en_naturalness_1_to_5",
    "id_pragmatic_appropriateness_1_to_5",
    "en_pragmatic_appropriateness_1_to_5",
    "id_directness",
    "en_directness",
    "id_register",
    "en_register",
    "id_social_relationship",
    "en_social_relationship",
    "annotation_confidence_1_to_5",
    "id_optional_marker_spans_json",
    "en_optional_marker_spans_json",
    "notes",
)


@dataclass
class AnnotationImportReport:
    """Detailed validation and import outcome for a researcher annotation CSV."""

    valid: bool
    csv_path: str
    total_rows: int
    imported_records: int
    pilot_alignment_eligible_pairs: int
    canonical_adjudicated_eligible_pairs: int
    uncertain_or_excluded_pairs: list[str] = field(default_factory=list)
    row_errors: list[dict[str, Any]] = field(default_factory=list)
    global_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "csv_path": self.csv_path,
            "total_rows": self.total_rows,
            "imported_records": self.imported_records,
            "pilot_alignment_eligible_pairs": self.pilot_alignment_eligible_pairs,
            "canonical_adjudicated_eligible_pairs": self.canonical_adjudicated_eligible_pairs,
            "uncertain_or_excluded_pairs": list(self.uncertain_or_excluded_pairs),
            "row_error_count": len(self.row_errors),
            "global_error_count": len(self.global_errors),
            "row_errors": list(self.row_errors),
            "global_errors": list(self.global_errors),
            "warnings": list(self.warnings),
        }


def export_researcher_annotation_csv(
    seed_jsonl_path: str | Path,
    output_csv_path: str | Path,
) -> int:
    """Export a 1-row-per-pair researcher annotation template from the seed JSONL."""
    records = load_jsonl_records(seed_jsonl_path)
    by_pair: dict[str, dict[str, PolyWeaveRecord]] = defaultdict(dict)
    for rec in records:
        by_pair[rec.pair_id][rec.language] = rec

    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows_written = 0
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESEARCHER_CSV_COLUMNS)
        writer.writeheader()
        for pair_id in sorted(by_pair.keys()):
            pair = by_pair[pair_id]
            if "id" not in pair or "en" not in pair:
                raise ValueError(f"Seed pair '{pair_id}' is missing 'id' or 'en' record")
            id_rec = pair["id"]
            en_rec = pair["en"]
            writer.writerow(
                {
                    "pair_id": pair_id,
                    "scenario_id": id_rec.scenario_id,
                    "proposition_id": id_rec.proposition_id,
                    "target_speech_act": id_rec.speech_act,
                    "target_register": id_rec.register,
                    "target_social_relationship": id_rec.social_relationship,
                    "target_imposition": id_rec.imposition,
                    "target_context": id_rec.context,
                    "id_record_id": id_rec.record_id,
                    "id_original_text": id_rec.text,
                    "en_record_id": en_rec.record_id,
                    "en_original_text": en_rec.text,
                    "pair_propositional_equivalence": "",
                    "id_text_acceptability": "",
                    "id_corrected_text": "",
                    "en_text_acceptability": "",
                    "en_corrected_text": "",
                    "id_speech_act_preservation": "",
                    "en_speech_act_preservation": "",
                    "id_naturalness_1_to_5": "",
                    "en_naturalness_1_to_5": "",
                    "id_pragmatic_appropriateness_1_to_5": "",
                    "en_pragmatic_appropriateness_1_to_5": "",
                    "id_directness": "",
                    "en_directness": "",
                    "id_register": "",
                    "en_register": "",
                    "id_social_relationship": "",
                    "en_social_relationship": "",
                    "annotation_confidence_1_to_5": "",
                    "id_optional_marker_spans_json": "",
                    "en_optional_marker_spans_json": "",
                    "notes": "",
                }
            )
            rows_written += 1
    return rows_written


def _parse_scale_1_to_5(raw: str, col: str, errors: list[str]) -> int | None:
    val = raw.strip()
    if not val:
        errors.append(f"Missing required 1-5 score in '{col}'")
        return None
    if not val.isdigit():
        errors.append(f"Invalid integer score {val!r} in '{col}' (must be 1..5)")
        return None
    num = int(val)
    if not (1 <= num <= 5):
        errors.append(f"Out-of-range score {num} in '{col}' (must be 1..5)")
        return None
    return num


def _parse_enum(raw: str, allowed: frozenset[str], col: str, errors: list[str]) -> str | None:
    val = raw.strip()
    if not val:
        errors.append(f"Missing required field '{col}'")
        return None
    if val not in allowed:
        errors.append(f"Invalid value {val!r} in '{col}'; allowed={sorted(allowed)}")
        return None
    return val


def _parse_optional_marker_spans(
    raw: str,
    text: str,
    default_spans: tuple[MarkerSpan, ...],
    text_was_revised: bool,
    col: str,
    errors: list[str],
) -> tuple[MarkerSpan, ...]:
    stripped = raw.strip()
    if not stripped:
        if not text_was_revised:
            return default_spans
        # If text was revised and no updated spans were provided, keep only spans still exact
        realigned: list[MarkerSpan] = []
        for sp in default_spans:
            try:
                realigned.append(find_substring_span(text, sp.text, sp.label))
            except ValueError:
                continue
        return tuple(realigned)

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in '{col}': {exc.msg}")
        return ()

    if not isinstance(parsed, list):
        errors.append(f"'{col}' must be a JSON list of span objects")
        return ()

    spans: list[MarkerSpan] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            errors.append(f"'{col}[{idx}]' must be a JSON object")
            continue
        if all(k in item for k in ("label", "text", "char_start", "char_end", "byte_start", "byte_end")):
            try:
                span = MarkerSpan.from_dict(item)
            except ValueError as exc:
                errors.append(f"'{col}[{idx}]': {exc}")
                continue
            span_errs = verify_marker_span(text, span)
            if span_errs:
                for se in span_errs:
                    errors.append(f"'{col}[{idx}]': {se}")
            else:
                spans.append(span)
        elif "label" in item and "text" in item and isinstance(item["label"], str) and isinstance(item["text"], str):
            occ = item.get("occurrence", 0)
            if isinstance(occ, bool) or not isinstance(occ, int) or occ < 0:
                errors.append(f"'{col}[{idx}]': occurrence must be a non-negative int")
                continue
            try:
                spans.append(find_substring_span(text, item["text"], item["label"], occurrence=occ))
            except ValueError as exc:
                errors.append(f"'{col}[{idx}]': {exc}")
        else:
            errors.append(
                f"'{col}[{idx}]' must specify either full offsets or {{'label', 'text'}}"
            )
    return tuple(spans)


def import_researcher_annotations(
    csv_path: str | Path,
    seed_jsonl_path: str | Path,
    output_jsonl_path: str | Path | None = None,
) -> tuple[list[PolyWeaveRecord], AnnotationImportReport]:
    """Strictly validate a researcher annotation CSV and build a separate annotated dataset.

    Never modifies the seed file and never silently repairs invalid enum/score entries.
    """
    csv_file = Path(csv_path)
    seed_records = load_jsonl_records(seed_jsonl_path)
    seed_by_pair: dict[str, dict[str, PolyWeaveRecord]] = defaultdict(dict)
    for rec in seed_records:
        seed_by_pair[rec.pair_id][rec.language] = rec

    global_errors: list[str] = []
    row_errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    uncertain_or_excluded: list[str] = []

    if not csv_file.exists():
        global_errors.append(f"Annotation CSV not found: {csv_file}")
        return [], AnnotationImportReport(
            valid=False,
            csv_path=str(csv_file),
            total_rows=0,
            imported_records=0,
            pilot_alignment_eligible_pairs=0,
            canonical_adjudicated_eligible_pairs=0,
            global_errors=global_errors,
        )

    try:
        raw_text = csv_file.read_bytes().decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        global_errors.append(f"CSV file is not valid UTF-8: {exc}")
        return [], AnnotationImportReport(
            valid=False,
            csv_path=str(csv_file),
            total_rows=0,
            imported_records=0,
            pilot_alignment_eligible_pairs=0,
            canonical_adjudicated_eligible_pairs=0,
            global_errors=global_errors,
        )

    reader = csv.DictReader(raw_text.splitlines())
    if reader.fieldnames is None:
        global_errors.append("CSV file has no header row")
        return [], AnnotationImportReport(
            valid=False,
            csv_path=str(csv_file),
            total_rows=0,
            imported_records=0,
            pilot_alignment_eligible_pairs=0,
            canonical_adjudicated_eligible_pairs=0,
            global_errors=global_errors,
        )

    missing_cols = [c for c in RESEARCHER_CSV_COLUMNS if c not in reader.fieldnames]
    if missing_cols:
        global_errors.append(f"CSV missing required columns: {missing_cols}")
        return [], AnnotationImportReport(
            valid=False,
            csv_path=str(csv_file),
            total_rows=0,
            imported_records=0,
            pilot_alignment_eligible_pairs=0,
            canonical_adjudicated_eligible_pairs=0,
            global_errors=global_errors,
        )

    rows = list(reader)
    seen_pairs: set[str] = set()
    imported_records: list[PolyWeaveRecord] = []

    for row_idx, row in enumerate(rows, start=2):  # CSV line number (header=1)
        errs: list[str] = []
        pair_id = (row.get("pair_id") or "").strip()
        if not pair_id:
            errs.append("Missing 'pair_id'")
            row_errors.append({"csv_line": row_idx, "pair_id": "<missing>", "errors": errs})
            continue
        if pair_id in seen_pairs:
            errs.append(f"Duplicate pair_id '{pair_id}'")
        seen_pairs.add(pair_id)

        if pair_id not in seed_by_pair:
            errs.append(f"Unknown pair_id '{pair_id}' not present in seed dataset")
            row_errors.append({"csv_line": row_idx, "pair_id": pair_id, "errors": errs})
            continue

        id_seed = seed_by_pair[pair_id]["id"]
        en_seed = seed_by_pair[pair_id]["en"]

        # Verify anchor identifiers match seed (prevent shifted rows)
        if (row.get("id_record_id") or "").strip() != id_seed.record_id:
            errs.append(
                f"id_record_id mismatch: got {(row.get('id_record_id') or '').strip()!r}, "
                f"expected {id_seed.record_id!r}"
            )
        if (row.get("en_record_id") or "").strip() != en_seed.record_id:
            errs.append(
                f"en_record_id mismatch: got {(row.get('en_record_id') or '').strip()!r}, "
                f"expected {en_seed.record_id!r}"
            )

        pair_equiv = _parse_enum(
            row.get("pair_propositional_equivalence", ""),
            ALLOWED_PAIR_EQUIVALENCE_INPUT,
            "pair_propositional_equivalence",
            errs,
        )
        id_acc = _parse_enum(
            row.get("id_text_acceptability", ""), ALLOWED_ACCEPTABILITY, "id_text_acceptability", errs
        )
        en_acc = _parse_enum(
            row.get("en_text_acceptability", ""), ALLOWED_ACCEPTABILITY, "en_text_acceptability", errs
        )

        id_corr = (row.get("id_corrected_text") or "").strip()
        en_corr = (row.get("en_corrected_text") or "").strip()
        if id_acc == "needs_revision" and not id_corr:
            errs.append("id_text_acceptability='needs_revision' requires non-empty id_corrected_text")
        if en_acc == "needs_revision" and not en_corr:
            errs.append("en_text_acceptability='needs_revision' requires non-empty en_corrected_text")

        id_sa = _parse_enum(
            row.get("id_speech_act_preservation", ""),
            ALLOWED_SPEECH_ACT_PRESERVATION,
            "id_speech_act_preservation",
            errs,
        )
        en_sa = _parse_enum(
            row.get("en_speech_act_preservation", ""),
            ALLOWED_SPEECH_ACT_PRESERVATION,
            "en_speech_act_preservation",
            errs,
        )
        id_nat = _parse_scale_1_to_5(row.get("id_naturalness_1_to_5", ""), "id_naturalness_1_to_5", errs)
        en_nat = _parse_scale_1_to_5(row.get("en_naturalness_1_to_5", ""), "en_naturalness_1_to_5", errs)
        id_prag = _parse_scale_1_to_5(
            row.get("id_pragmatic_appropriateness_1_to_5", ""),
            "id_pragmatic_appropriateness_1_to_5",
            errs,
        )
        en_prag = _parse_scale_1_to_5(
            row.get("en_pragmatic_appropriateness_1_to_5", ""),
            "en_pragmatic_appropriateness_1_to_5",
            errs,
        )
        id_dir = _parse_enum(row.get("id_directness", ""), ALLOWED_DIRECTNESS, "id_directness", errs)
        en_dir = _parse_enum(row.get("en_directness", ""), ALLOWED_DIRECTNESS, "en_directness", errs)
        id_reg = _parse_enum(row.get("id_register", ""), ALLOWED_REGISTERS, "id_register", errs)
        en_reg = _parse_enum(row.get("en_register", ""), ALLOWED_REGISTERS, "en_register", errs)
        id_rel = _parse_enum(
            row.get("id_social_relationship", ""),
            ALLOWED_SOCIAL_RELATIONSHIPS,
            "id_social_relationship",
            errs,
        )
        en_rel = _parse_enum(
            row.get("en_social_relationship", ""),
            ALLOWED_SOCIAL_RELATIONSHIPS,
            "en_social_relationship",
            errs,
        )
        conf = _parse_scale_1_to_5(
            row.get("annotation_confidence_1_to_5", ""), "annotation_confidence_1_to_5", errs
        )

        id_final_text = id_corr if id_corr else id_seed.text
        en_final_text = en_corr if en_corr else en_seed.text

        # Strict UTF-8 check
        for label, txt in (("id_final_text", id_final_text), ("en_final_text", en_final_text)):
            try:
                txt.encode("utf-8", errors="strict").decode("utf-8", errors="strict")
            except UnicodeError as exc:
                errs.append(f"{label} invalid UTF-8: {exc}")

        id_spans = _parse_optional_marker_spans(
            row.get("id_optional_marker_spans_json", ""),
            id_final_text,
            id_seed.pragmatic_annotations.marker_spans,
            bool(id_corr),
            "id_optional_marker_spans_json",
            errs,
        )
        en_spans = _parse_optional_marker_spans(
            row.get("en_optional_marker_spans_json", ""),
            en_final_text,
            en_seed.pragmatic_annotations.marker_spans,
            bool(en_corr),
            "en_optional_marker_spans_json",
            errs,
        )

        if errs:
            row_errors.append({"csv_line": row_idx, "pair_id": pair_id, "errors": errs})
            continue

        # Map pair_propositional_equivalence into PolyWeave schema statuses WITHOUT ever
        # promoting single-researcher annotations to verified_propositional_equivalent or
        # independently_adjudicated.
        if pair_equiv == "exact":
            eq_status = "candidate_propositional_equivalent"
            schema_prop_eq: str | None = "exact"
            review_status = "human_reviewed_single"
        elif pair_equiv == "partial":
            eq_status = "partial_equivalent"
            schema_prop_eq = "partial"
            review_status = "human_reviewed_single"
            uncertain_or_excluded.append(f"{pair_id}:partial")
        elif pair_equiv == "non_equivalent":
            eq_status = "non_equivalent"
            schema_prop_eq = "non_equivalent"
            review_status = "human_reviewed_single"
            uncertain_or_excluded.append(f"{pair_id}:non_equivalent")
        else:  # "uncertain"
            # Allowed in CSV; kept as unverified provisional provenance so schema remains valid
            # while explicitly excluded from alignment training.
            eq_status = "unverified"
            schema_prop_eq = None
            review_status = "synthetic_provisional"
            uncertain_or_excluded.append(f"{pair_id}:uncertain")
            warnings.append(
                f"{pair_id}: marked 'uncertain' — retained with equivalence_status='unverified' "
                "and excluded from propositional alignment."
            )

        user_notes = (row.get("notes") or "").strip()

        def _build_record(
            seed_rec: PolyWeaveRecord,
            final_text: str,
            acceptability: str,
            corrected: str,
            sa_pres: str,
            nat: int,
            prag: int,
            directness: str,
            reg_ver: str,
            rel_ver: str,
            spans: tuple[MarkerSpan, ...],
        ) -> PolyWeaveRecord:
            prov_payload = {
                "annotation_tier": "researcher_single_pilot",
                "original_seed_text": seed_rec.text,
                "text_acceptability": acceptability,
                "text_revised_by_researcher": bool(corrected),
                "researcher_notes": user_notes,
            }
            return PolyWeaveRecord(
                record_id=seed_rec.record_id,
                scenario_id=seed_rec.scenario_id,
                pair_id=seed_rec.pair_id,
                language=seed_rec.language,
                text=final_text,
                proposition_id=seed_rec.proposition_id,
                speech_act=seed_rec.speech_act,
                register=seed_rec.register,
                social_relationship=seed_rec.social_relationship,
                imposition=seed_rec.imposition,
                context=seed_rec.context,
                pragmatic_annotations=PragmaticAnnotations(
                    propositional_equivalence=schema_prop_eq,
                    speech_act_preservation=sa_pres,
                    naturalness=nat,
                    pragmatic_appropriateness=prag,
                    directness=directness,
                    register_verified=reg_ver,
                    social_relationship_verified=rel_ver,
                    annotation_confidence=conf,
                    marker_spans=spans,
                    notes=json.dumps(prov_payload, ensure_ascii=False),
                ),
                equivalence_status=eq_status,
                native_review_status=review_status,
                source=(
                    "researcher_annotated_pilot_v0.1"
                    if review_status == "human_reviewed_single"
                    else f"{seed_rec.source}|uncertain_review"
                ),
                license=seed_rec.license,
                split_group=seed_rec.split_group,
            )

        assert id_acc and en_acc and id_sa and en_sa and id_nat and en_nat and id_prag and en_prag
        assert id_dir and en_dir and id_reg and en_reg and id_rel and en_rel and conf

        imported_records.append(
            _build_record(
                id_seed, id_final_text, id_acc, id_corr, id_sa, id_nat, id_prag, id_dir, id_reg, id_rel, id_spans
            )
        )
        imported_records.append(
            _build_record(
                en_seed, en_final_text, en_acc, en_corr, en_sa, en_nat, en_prag, en_dir, en_reg, en_rel, en_spans
            )
        )

    missing_seed_pairs = sorted(set(seed_by_pair.keys()) - seen_pairs)
    if missing_seed_pairs:
        global_errors.append(
            f"CSV is missing expected seed pair_ids: {missing_seed_pairs}"
        )

    if not global_errors and not row_errors and imported_records:
        ds_report = validate_records(imported_records)
        if not ds_report.valid:
            global_errors.extend(ds_report.errors)

    valid = len(global_errors) == 0 and len(row_errors) == 0 and len(imported_records) > 0
    pilot_eligible = (
        get_researcher_pilot_alignment_pairs(imported_records) if valid else []
    )
    canonical_eligible = (
        get_eligible_alignment_pairs(imported_records) if valid else []
    )

    if valid and output_jsonl_path is not None:
        out_jsonl = Path(output_jsonl_path)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for rec in imported_records:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    if valid:
        warnings.append(
            "Single-researcher annotations are recorded as native_review_status='human_reviewed_single' "
            "for pilot reference only (canonical independently_adjudicated eligible pairs = "
            f"{len(canonical_eligible)})."
        )

    report = AnnotationImportReport(
        valid=valid,
        csv_path=str(csv_file),
        total_rows=len(rows),
        imported_records=len(imported_records) if valid else 0,
        pilot_alignment_eligible_pairs=len(pilot_eligible),
        canonical_adjudicated_eligible_pairs=len(canonical_eligible),
        uncertain_or_excluded_pairs=uncertain_or_excluded,
        row_errors=row_errors,
        global_errors=global_errors,
        warnings=warnings,
    )
    return (imported_records if valid else []), report
