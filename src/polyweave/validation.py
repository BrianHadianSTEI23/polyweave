"""Comprehensive dataset validator and pair-level alignment eligibility gate.

Checks:
1. Valid UTF-8 encoding and JSONL syntax.
2. Required fields, strict types, and controlled enum values.
3. Exact UTF-8 byte-offset alignment (including multibyte text).
4. Cross-lingual pair consistency (`id` + `en` matching scenario/proposition/context metadata).
5. Annotation completeness, equivalence/annotation consistency, and strict provenance gating.
6. Explicit pair-level `L_content` alignment eligibility (8 mandatory conditions).
7. Zero scenario/pair/proposition leakage across splits when split assignments are provided.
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
    GROUND_TRUTH_ELIGIBLE_STATUS,
    HUMAN_REVIEWED_STATUSES,
    PolyWeaveRecord,
)
from .splitting import verify_no_split_leakage
from .utf8_alignment import verify_marker_span

PAIR_SHARED_METADATA_FIELDS: tuple[str, ...] = (
    "scenario_id",
    "proposition_id",
    "speech_act",
    "register",
    "social_relationship",
    "imposition",
    "context",
    "split_group",
)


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


@dataclass(frozen=True)
class PairEligibilityResult:
    """Pair-level eligibility verdict for selective cross-lingual alignment (`L_content`)."""

    pair_id: str
    eligible: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "pair_id": self.pair_id,
            "eligible": self.eligible,
            "reasons": list(self.reasons),
        }


def _check_scale(value: int | None, field_name: str, record_id: str, required: bool) -> list[str]:
    errs: list[str] = []
    if value is None:
        if required:
            errs.append(f"{record_id}: missing required human annotation '{field_name}'")
        return errs
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 5):
        errs.append(f"{record_id}: '{field_name}' must be an integer in 1..5, got {value!r}")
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
    if not isinstance(value, str) or value not in allowed:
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
        if not isinstance(rid, str) or not rid.strip():
            errors.append("Encountered record with empty or non-string record_id")
            rid = repr(rid)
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
        if isinstance(rec.text, str):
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

        # Strict provenance gating: verified_propositional_equivalent requires independent adjudication
        ann = rec.pragmatic_annotations
        if rec.equivalence_status == "verified_propositional_equivalent":
            if rec.native_review_status != GROUND_TRUTH_ELIGIBLE_STATUS:
                errors.append(
                    f"{rid}: provenance violation — equivalence_status="
                    "'verified_propositional_equivalent' requires "
                    f"native_review_status='{GROUND_TRUTH_ELIGIBLE_STATUS}', "
                    f"got '{rec.native_review_status}'"
                )
            if ann.propositional_equivalence != "exact":
                errors.append(
                    f"{rid}: annotation/status inconsistency — equivalence_status="
                    "'verified_propositional_equivalent' requires "
                    "pragmatic_annotations.propositional_equivalence='exact', "
                    f"got {ann.propositional_equivalence!r}"
                )

        # Consistency checks for partial / non_equivalent status vs. propositional_equivalence
        if (
            rec.equivalence_status == "partial_equivalent"
            and ann.propositional_equivalence is not None
            and ann.propositional_equivalence != "partial"
        ):
            errors.append(
                f"{rid}: annotation/status inconsistency — equivalence_status='partial_equivalent' "
                f"disagrees with propositional_equivalence={ann.propositional_equivalence!r}"
            )
        if (
            rec.equivalence_status == "non_equivalent"
            and ann.propositional_equivalence is not None
            and ann.propositional_equivalence != "non_equivalent"
        ):
            errors.append(
                f"{rid}: annotation/status inconsistency — equivalence_status='non_equivalent' "
                f"disagrees with propositional_equivalence={ann.propositional_equivalence!r}"
            )

        # Annotation completeness checks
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
        if isinstance(rec.text, str):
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
            errors.append(
                f"pair_id '{pid}': incomplete pair (expected 2 records, found {len(members)})"
            )
            continue
        if len(members) > 2:
            errors.append(
                f"pair_id '{pid}': oversized pair (expected 2 records, found {len(members)})"
            )
            continue
        if len(langs) != len(set(langs)):
            errors.append(f"pair_id '{pid}': duplicate language entries {langs}")
        if set(langs) != ALLOWED_LANGUAGES:
            errors.append(
                f"pair_id '{pid}': expected languages {sorted(ALLOWED_LANGUAGES)}, got {sorted(set(langs))}"
            )

        ref, other = members[0], members[1]
        for shared_field in PAIR_SHARED_METADATA_FIELDS:
            if getattr(other, shared_field) != getattr(ref, shared_field):
                errors.append(
                    f"pair_id '{pid}': mismatch on '{shared_field}' between "
                    f"{ref.record_id} ({getattr(ref, shared_field)!r}) and "
                    f"{other.record_id} ({getattr(other, shared_field)!r})"
                )

        # Pair-level verified equivalence consistency: verified equivalence cannot hold asymmetrically
        verified_flags = [m.equivalence_status == "verified_propositional_equivalent" for m in members]
        if any(verified_flags) and not all(verified_flags):
            errors.append(
                f"pair_id '{pid}': asymmetric verified_propositional_equivalent status across pair members "
                f"({ref.record_id}={ref.equivalence_status!r}, {other.record_id}={other.equivalence_status!r})"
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


def check_pair_alignment_eligibility(
    pair_records: list[PolyWeaveRecord],
) -> PairEligibilityResult:
    """Strictly evaluate whether a pair is eligible for selective `L_content` alignment.

    ALL 8 conditions must hold:
    1. Exactly two records exist for the pair.
    2. One record is Indonesian (`id`).
    3. One record is English (`en`).
    4. Both records have `native_review_status == 'independently_adjudicated'`.
    5. Both records have `equivalence_status == 'verified_propositional_equivalent'`.
    6. Both records have `pragmatic_annotations.propositional_equivalence == 'exact'`.
    7. Both records share the validated `pair_id`, `proposition_id`, and all pair metadata.
    8. All required annotation, UTF-8 alignment, and provenance validation checks pass.
    """
    pair_id = pair_records[0].pair_id if pair_records else "<empty>"
    reasons: list[str] = []

    if len(pair_records) != 2:
        reasons.append(f"Expected exactly 2 records in pair, found {len(pair_records)}")
        return PairEligibilityResult(pair_id=pair_id, eligible=False, reasons=tuple(reasons))

    unique_pair_ids = {r.pair_id for r in pair_records}
    if len(unique_pair_ids) != 1:
        reasons.append(f"Records do not share a single pair_id: {sorted(unique_pair_ids)}")

    langs = [r.language for r in pair_records]
    if sorted(langs) != ["en", "id"]:
        reasons.append(f"Pair must contain exactly one 'id' and one 'en' record, got {langs}")

    for rec in pair_records:
        if rec.native_review_status != GROUND_TRUTH_ELIGIBLE_STATUS:
            reasons.append(
                f"{rec.record_id}: native_review_status is '{rec.native_review_status}', "
                f"requires '{GROUND_TRUTH_ELIGIBLE_STATUS}'"
            )
        if rec.equivalence_status != "verified_propositional_equivalent":
            reasons.append(
                f"{rec.record_id}: equivalence_status is '{rec.equivalence_status}', "
                "requires 'verified_propositional_equivalent'"
            )
        if rec.pragmatic_annotations.propositional_equivalence != "exact":
            reasons.append(
                f"{rec.record_id}: pragmatic_annotations.propositional_equivalence is "
                f"{rec.pragmatic_annotations.propositional_equivalence!r}, requires 'exact'"
            )

    ref, other = pair_records[0], pair_records[1]
    for shared_field in PAIR_SHARED_METADATA_FIELDS:
        if getattr(other, shared_field) != getattr(ref, shared_field):
            reasons.append(
                f"Pair metadata mismatch on '{shared_field}': "
                f"{getattr(ref, shared_field)!r} != {getattr(other, shared_field)!r}"
            )

    report = validate_records(pair_records)
    if not report.valid:
        for err in report.errors:
            reasons.append(f"Validation failure: {err}")

    return PairEligibilityResult(
        pair_id=pair_id,
        eligible=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def evaluate_alignment_eligibility(
    records: list[PolyWeaveRecord],
) -> dict[str, PairEligibilityResult]:
    """Evaluate `L_content` alignment eligibility for every `pair_id` in `records`."""
    by_pair: dict[str, list[PolyWeaveRecord]] = defaultdict(list)
    for rec in records:
        by_pair[rec.pair_id].append(rec)
    return {
        pid: check_pair_alignment_eligibility(members)
        for pid, members in sorted(by_pair.items())
    }


def get_eligible_alignment_pairs(
    records: list[PolyWeaveRecord],
) -> list[tuple[PolyWeaveRecord, PolyWeaveRecord]]:
    """Return `(id_record, en_record)` tuples strictly eligible for `L_content` alignment."""
    by_pair: dict[str, list[PolyWeaveRecord]] = defaultdict(list)
    for rec in records:
        by_pair[rec.pair_id].append(rec)

    eligible_pairs: list[tuple[PolyWeaveRecord, PolyWeaveRecord]] = []
    for pid, members in sorted(by_pair.items()):
        verdict = check_pair_alignment_eligibility(members)
        if verdict.eligible:
            by_lang = {m.language: m for m in members}
            eligible_pairs.append((by_lang["id"], by_lang["en"]))
    return eligible_pairs


def check_researcher_pilot_alignment_eligibility(
    pair_records: list[PolyWeaveRecord],
) -> PairEligibilityResult:
    """Evaluate pair-level eligibility for the single-researcher BLT-1B pilot (`E1`).

    This gate is strictly separate from the canonical independently adjudicated
    `get_eligible_alignment_pairs()` gate (which remains unchanged). It admits
    a pair ONLY when all six pilot conditions hold:
    1. Exactly one Indonesian (`id`) and one English (`en`) record exist.
    2. Both records share consistent `pair_id`, `proposition_id`, and pair metadata.
    3. Both records are manually annotated (`native_review_status` in
       `{'human_reviewed_single', 'independently_adjudicated'}`).
    4. Both records have explicit, compatible pair-level annotation results.
    5. All required annotation fields, enums, and UTF-8 marker spans pass validation.
    6. Both records are marked `pragmatic_annotations.propositional_equivalence == 'exact'`.

    Partial and non-equivalent pairs remain in the dataset for pragmatic analysis
    but are excluded from exact propositional alignment training.
    """
    pair_id = pair_records[0].pair_id if pair_records else "<empty>"
    reasons: list[str] = []

    if len(pair_records) != 2:
        reasons.append(f"Expected exactly 2 records in pair, found {len(pair_records)}")
        return PairEligibilityResult(pair_id=pair_id, eligible=False, reasons=tuple(reasons))

    unique_pair_ids = {r.pair_id for r in pair_records}
    if len(unique_pair_ids) != 1:
        reasons.append(f"Records do not share a single pair_id: {sorted(unique_pair_ids)}")

    langs = [r.language for r in pair_records]
    if sorted(langs) != ["en", "id"]:
        reasons.append(f"Pair must contain exactly one 'id' and one 'en' record, got {langs}")

    for rec in pair_records:
        if rec.native_review_status not in HUMAN_REVIEWED_STATUSES:
            reasons.append(
                f"{rec.record_id}: native_review_status is '{rec.native_review_status}', "
                f"pilot requires one of {sorted(HUMAN_REVIEWED_STATUSES)}"
            )
        if rec.pragmatic_annotations.propositional_equivalence != "exact":
            reasons.append(
                f"{rec.record_id}: pragmatic_annotations.propositional_equivalence is "
                f"{rec.pragmatic_annotations.propositional_equivalence!r}, "
                "pilot alignment requires 'exact'"
            )

    ref, other = pair_records[0], pair_records[1]
    for shared_field in PAIR_SHARED_METADATA_FIELDS:
        if getattr(other, shared_field) != getattr(ref, shared_field):
            reasons.append(
                f"Pair metadata mismatch on '{shared_field}': "
                f"{getattr(ref, shared_field)!r} != {getattr(other, shared_field)!r}"
            )

    if (
        ref.pragmatic_annotations.propositional_equivalence
        != other.pragmatic_annotations.propositional_equivalence
    ):
        reasons.append(
            "Pair-level propositional_equivalence mismatch across members: "
            f"{ref.pragmatic_annotations.propositional_equivalence!r} != "
            f"{other.pragmatic_annotations.propositional_equivalence!r}"
        )

    report = validate_records(pair_records)
    if not report.valid:
        for err in report.errors:
            reasons.append(f"Validation failure: {err}")

    return PairEligibilityResult(
        pair_id=pair_id,
        eligible=len(reasons) == 0,
        reasons=tuple(reasons),
    )


def get_researcher_pilot_alignment_pairs(
    records: list[PolyWeaveRecord],
) -> list[tuple[PolyWeaveRecord, PolyWeaveRecord]]:
    """Return `(id_record, en_record)` pairs eligible for the researcher-annotated pilot.

    Does NOT weaken or modify `get_eligible_alignment_pairs()`.
    """
    by_pair: dict[str, list[PolyWeaveRecord]] = defaultdict(list)
    for rec in records:
        by_pair[rec.pair_id].append(rec)

    eligible_pairs: list[tuple[PolyWeaveRecord, PolyWeaveRecord]] = []
    for pid, members in sorted(by_pair.items()):
        verdict = check_researcher_pilot_alignment_eligibility(members)
        if verdict.eligible:
            by_lang = {m.language: m for m in members}
            eligible_pairs.append((by_lang["id"], by_lang["en"]))
    return eligible_pairs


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
