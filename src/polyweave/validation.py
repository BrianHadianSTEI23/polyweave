"""Comprehensive dataset validator for PolyWeave JSONL corpora.

Checks:
1. Valid UTF-8 encoding and JSONL syntax.
2. Required fields and controlled enum values.
3. Exact UTF-8 byte-offset alignment (including multibyte text).
4. Cross-lingual pair consistency (`id` + `en` matching scenario/proposition/context metadata).
5. Annotation completeness and strict provenance gating (provisional vs. human-adjudicated).
6. Zero scenario/pair/proposition leakage across splits when split assignments are provided.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import load_jsonl_records
from .schema import (
    ALLOWED_CONTEXTS,
    ALLOWED_DIRECTNESS,
    ALLOWED_EQUIVALENCE_STATUSES,
    ALLOWED_IMPOSITION_LEVELS,
    ALLOWED_LANGUAGES,
    ALLOWED_NATIVE_REVIEW_STATUSES,
    ALLOWED_PROPOSITIONAL_EQUIVALENCE,
    ALLOWED_REGISTERS,
    ALLOWED_SOCIAL_RELATIONSHIPS,
    ALLOWED_SPEECH_ACTS,
    ALLOWED_SPEECH_ACT_PRESERVATION,
    HUMAN_REVIEWED_STATUSES,
    PROVISIONAL_REVIEW_STATUSES,
    PolyWeaveRecord,
)
from .splitting import verify_no_split_leakage
from .utf8_alignment import verify_marker_span


@dataclass
class ValidationReport:
    """Structured result from dataset validation."""

    valid: bool
    record_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "record_count": self.record_count,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _check_scale(value: int | None, field_name: str, record_id: str, required: bool) -> list[str]:
    errs: list[str] = []
    if value is None:
        if required:
            errs.append(f"{record_id}: missing required human annotation '{field_name}'")
        return errs
    if not (1 <= value <= 5):
        errs.append(f"{record_id}: '{field_name}' must be in 1..5, got {value}")
    return errs


def _check_enum(
    value: str | None,
    allowed: frozenset[str],
    field_name: str,
    record_id: str,
    required: bool,
) -> list[str]:
    errs: list[str] = []
    if value is None:
        if required:
            errs.append(f"{record_id}: missing required annotation '{field_name}'")
        return errs
    if value not in allowed:
        errs.append(
            f"{record_id}: invalid '{field_name}' value {value!r}; allowed={sorted(allowed)}"
        )
    return errs


def validate_records(
    records: list[PolyWeaveRecord],
    split_assignments: dict[str, str] | None = None,
) -> ValidationReport:
    """Validate an in-memory sequence of `PolyWeaveRecord` objects."""
    errors: list[str] = []
    warnings: list[str] = []

    if not records:
        errors.append("Dataset contains zero records")
        return ValidationReport(valid=False, record_count=0, errors=errors, warnings=warnings)

    seen_record_ids: set[str] = set()
    by_pair: dict[str, list[PolyWeaveRecord]] = defaultdict(list)
    scenario_to_groups: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        rid = rec.record_id

        # Uniqueness and non-empty string checks
        if not rid.strip():
            errors.append("Encountered record with empty record_id")
        elif rid in seen_record_ids:
            errors.append(f"{rid}: duplicate record_id")
        seen_record_ids.add(rid)

        for attr_name in (
            "scenario_id",
            "pair_id",
            "text",
            "proposition_id",
            "source",
            "license",
            "split_group",
        ):
            val = getattr(rec, attr_name)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{rid}: field '{attr_name}' must be a non-empty string")

        # Strict UTF-8 round-trip check on text
        try:
            rec.text.encode("utf-8", errors="strict").decode("utf-8", errors="strict")
        except UnicodeError as exc:
            errors.append(f"{rid}: invalid UTF-8 text: {exc}")

        # Controlled label vocabulary checks
        errors.extend(_check_enum(rec.language, ALLOWED_LANGUAGES, "language", rid, required=True))
        errors.extend(
            _check_enum(rec.speech_act, ALLOWED_SPEECH_ACTS, "speech_act", rid, required=True)
        )
        errors.extend(
            _check_enum(rec.register, ALLOWED_REGISTERS, "register", rid, required=True)
        )
        errors.extend(
            _check_enum(
                rec.social_relationship,
                ALLOWED_SOCIAL_RELATIONSHIPS,
                "social_relationship",
                rid,
                required=True,
            )
        )
        errors.extend(
            _check_enum(
                rec.imposition, ALLOWED_IMPOSITION_LEVELS, "imposition", rid, required=True
            )
        )
        errors.extend(_check_enum(rec.context, ALLOWED_CONTEXTS, "context", rid, required=True))
        errors.extend(
            _check_enum(
                rec.equivalence_status,
                ALLOWED_EQUIVALENCE_STATUSES,
                "equivalence_status",
                rid,
                required=True,
            )
        )
        errors.extend(
            _check_enum(
                rec.native_review_status,
                ALLOWED_NATIVE_REVIEW_STATUSES,
                "native_review_status",
                rid,
                required=True,
            )
        )

        # Provenance gating: provisional records must never claim verified propositional equivalence
        if (
            rec.native_review_status in PROVISIONAL_REVIEW_STATUSES
            and rec.equivalence_status == "verified_propositional_equivalent"
        ):
            errors.append(
                f"{rid}: provenance violation — '{rec.native_review_status}' record cannot have "
                "equivalence_status='verified_propositional_equivalent'"
            )

        # Annotation checks
        ann = rec.pragmatic_annotations
        human_required = rec.native_review_status in HUMAN_REVIEWED_STATUSES
        errors.extend(
            _check_enum(
                ann.propositional_equivalence,
                ALLOWED_PROPOSITIONAL_EQUIVALENCE,
                "pragmatic_annotations.propositional_equivalence",
                rid,
                required=human_required,
            )
        )
        errors.extend(
            _check_enum(
                ann.speech_act_preservation,
                ALLOWED_SPEECH_ACT_PRESERVATION,
                "pragmatic_annotations.speech_act_preservation",
                rid,
                required=human_required,
            )
        )
        errors.extend(
            _check_scale(
                ann.naturalness, "pragmatic_annotations.naturalness", rid, required=human_required
            )
        )
        errors.extend(
            _check_scale(
                ann.pragmatic_appropriateness,
                "pragmatic_annotations.pragmatic_appropriateness",
                rid,
                required=human_required,
            )
        )
        errors.extend(
            _check_enum(
                ann.directness,
                ALLOWED_DIRECTNESS,
                "pragmatic_annotations.directness",
                rid,
                required=human_required,
            )
        )
        errors.extend(
            _check_enum(
                ann.register_verified,
                ALLOWED_REGISTERS,
                "pragmatic_annotations.register_verified",
                rid,
                required=human_required,
            )
        )
        errors.extend(
            _check_enum(
                ann.social_relationship_verified,
                ALLOWED_SOCIAL_RELATIONSHIPS,
                "pragmatic_annotations.social_relationship_verified",
                rid,
                required=human_required,
            )
        )
        errors.extend(
            _check_scale(
                ann.annotation_confidence,
                "pragmatic_annotations.annotation_confidence",
                rid,
                required=human_required,
            )
        )

        # UTF-8 byte-offset alignment checks for every marker span
        for span in ann.marker_spans:
            span_errors = verify_marker_span(rec.text, span)
            for msg in span_errors:
                errors.append(f"{rid}: {msg}")

        by_pair[rec.pair_id].append(rec)
        scenario_to_groups[rec.scenario_id].add(rec.split_group)

    # Ensure every scenario maps to a single split_group
    for sid, groups in sorted(scenario_to_groups.items()):
        if len(groups) > 1:
            errors.append(
                f"scenario_id '{sid}' maps to multiple split_groups: {sorted(groups)}"
            )

    # Cross-lingual pair integrity checks
    for pid, members in sorted(by_pair.items()):
        langs = [m.language for m in members]
        if len(members) < 2:
            errors.append(f"pair_id '{pid}': incomplete pair (found only {len(members)} record)")
            continue
        if len(langs) != len(set(langs)):
            errors.append(f"pair_id '{pid}': duplicate language entries {langs}")
        if set(langs) != ALLOWED_LANGUAGES:
            errors.append(
                f"pair_id '{pid}': expected languages {sorted(ALLOWED_LANGUAGES)}, got {sorted(set(langs))}"
            )

        ref = members[0]
        for other in members[1:]:
            for shared_field in (
                "scenario_id",
                "proposition_id",
                "speech_act",
                "register",
                "social_relationship",
                "imposition",
                "context",
                "split_group",
            ):
                if getattr(other, shared_field) != getattr(ref, shared_field):
                    errors.append(
                        f"pair_id '{pid}': mismatch on '{shared_field}' between "
                        f"{ref.record_id} ({getattr(ref, shared_field)!r}) and "
                        f"{other.record_id} ({getattr(other, shared_field)!r})"
                    )

    # Split leakage verification if split assignments supplied
    if split_assignments is not None:
        errors.extend(verify_no_split_leakage(records, split_assignments))

    provisional_count = sum(1 for r in records if r.is_provisional)
    if provisional_count > 0:
        warnings.append(
            f"{provisional_count}/{len(records)} records are provisional "
            "(synthetic_provisional or machine_candidate) and NOT independently validated ground truth."
        )

    return ValidationReport(
        valid=len(errors) == 0,
        record_count=len(records),
        errors=errors,
        warnings=warnings,
    )


def validate_dataset_file(
    path: str | Path,
    split_assignments: dict[str, str] | None = None,
) -> ValidationReport:
    """Load a JSONL dataset file from disk and run full validation."""
    try:
        records = load_jsonl_records(path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return ValidationReport(
            valid=False,
            record_count=0,
            errors=[f"Failed to load dataset file '{path}': {exc}"],
            warnings=[],
        )
    return validate_records(records, split_assignments=split_assignments)
