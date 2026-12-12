"""Tests for PolyWeave dataset schema, provenance gating, and label validation."""

from __future__ import annotations

from pathlib import Path
import pytest

from polyweave.dataset import load_jsonl_records
from polyweave.schema import MarkerSpan, PolyWeaveRecord, PragmaticAnnotations
from polyweave.validation import validate_dataset_file, validate_records

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed" / "id_en_pragmatic_seed.jsonl"


def _sample_record(**overrides) -> dict:
    base = {
        "record_id": "REC-TEST-01",
        "scenario_id": "SCN-TEST-01",
        "pair_id": "PAIR-TEST-01",
        "language": "id",
        "text": "Mohon maaf, Pak — saya belum bisa hadir hari ini.",
        "proposition_id": "PROP-TEST-01",
        "speech_act": "refusal",
        "register": "formal",
        "social_relationship": "superior",
        "imposition": "medium",
        "context": "professional",
        "pragmatic_annotations": {
            "propositional_equivalence": None,
            "speech_act_preservation": None,
            "naturalness": None,
            "pragmatic_appropriateness": None,
            "directness": "conventionally_indirect",
            "register_verified": None,
            "social_relationship_verified": None,
            "annotation_confidence": None,
            "marker_spans": [
                {
                    "label": "mitigator",
                    "text": "Mohon maaf",
                    "char_start": 0,
                    "char_end": 10,
                    "byte_start": 0,
                    "byte_end": 10,
                }
            ],
            "notes": "Provisional test record.",
        },
        "equivalence_status": "candidate_propositional_equivalent",
        "native_review_status": "synthetic_provisional",
        "source": "unit_test",
        "license": "CC-BY-4.0",
        "split_group": "SCN-TEST-01",
    }
    base.update(overrides)
    return base


def test_seed_dataset_validates_cleanly() -> None:
    report = validate_dataset_file(SEED_PATH)
    assert report.valid, f"Seed validation failed: {report.errors}"
    assert report.record_count >= 24
    # Must explicitly warn that provisional seed data is NOT validated ground truth
    assert any("provisional" in w.lower() for w in report.warnings)


def test_seed_records_marked_provisional_not_ground_truth() -> None:
    records = load_jsonl_records(SEED_PATH)
    assert all(r.native_review_status == "synthetic_provisional" for r in records)
    assert all(r.is_provisional for r in records)
    assert all(not r.is_ground_truth_eligible for r in records)


def test_missing_required_field_raises() -> None:
    data = _sample_record()
    del data["proposition_id"]
    with pytest.raises(ValueError, match="missing required fields"):
        PolyWeaveRecord.from_dict(data)


def test_invalid_enum_rejected() -> None:
    rec_id = PolyWeaveRecord.from_dict(_sample_record(register="hyper_formal"))
    rec_en = PolyWeaveRecord.from_dict(
        _sample_record(record_id="REC-TEST-02", language="en", text="I apologize, I cannot attend.")
    )
    report = validate_records([rec_id, rec_en])
    assert not report.valid
    assert any("invalid 'register'" in err for err in report.errors)


def test_provisional_record_cannot_claim_verified_equivalence() -> None:
    rec_id = PolyWeaveRecord.from_dict(
        _sample_record(equivalence_status="verified_propositional_equivalent")
    )
    rec_en = PolyWeaveRecord.from_dict(
        _sample_record(
            record_id="REC-TEST-02",
            language="en",
            text="I am sorry, I will not be able to attend today.",
            pragmatic_annotations={
                "propositional_equivalence": None,
                "speech_act_preservation": None,
                "naturalness": None,
                "pragmatic_appropriateness": None,
                "directness": "conventionally_indirect",
                "register_verified": None,
                "social_relationship_verified": None,
                "annotation_confidence": None,
                "marker_spans": [],
                "notes": "",
            },
        )
    )
    report = validate_records([rec_id, rec_en])
    assert not report.valid
    assert any("provenance violation" in err for err in report.errors)


def test_human_reviewed_record_requires_complete_annotations() -> None:
    rec_id = PolyWeaveRecord.from_dict(
        _sample_record(native_review_status="independently_adjudicated")
    )
    rec_en = PolyWeaveRecord.from_dict(
        _sample_record(
            record_id="REC-TEST-02",
            language="en",
            text="I cannot make it today.",
            native_review_status="independently_adjudicated",
            pragmatic_annotations={
                "propositional_equivalence": "exact",
                "speech_act_preservation": "preserved",
                "naturalness": 5,
                "pragmatic_appropriateness": 5,
                "directness": "direct",
                "register_verified": "formal",
                "social_relationship_verified": "superior",
                "annotation_confidence": 5,
                "marker_spans": [],
                "notes": "",
            },
        )
    )
    report = validate_records([rec_id, rec_en])
    assert not report.valid
    assert any("missing required" in err for err in report.errors)


def test_strict_type_validation_rejects_wrong_record_field_types() -> None:
    # Numeric text
    with pytest.raises(ValueError, match="Field 'text' must be a string"):
        PolyWeaveRecord.from_dict(_sample_record(text=12345))

    # Boolean language
    with pytest.raises(ValueError, match="Field 'language' must be a string"):
        PolyWeaveRecord.from_dict(_sample_record(language=True))

    # Null record_id
    with pytest.raises(ValueError, match="Field 'record_id' must be a string"):
        PolyWeaveRecord.from_dict(_sample_record(record_id=None))


def test_strict_type_validation_rejects_wrong_marker_span_types() -> None:
    # Floating-point UTF-8 byte offsets
    with pytest.raises(ValueError, match="marker_span.byte_end"):
        MarkerSpan.from_dict(
            {
                "label": "mitigator",
                "text": "Mohon maaf",
                "char_start": 0,
                "char_end": 10,
                "byte_start": 0,
                "byte_end": 10.0,
            }
        )

    # Boolean character offset (bool is a subclass of int in Python)
    with pytest.raises(ValueError, match="marker_span.char_start"):
        MarkerSpan.from_dict(
            {
                "label": "mitigator",
                "text": "Mohon maaf",
                "char_start": False,
                "char_end": 10,
                "byte_start": 0,
                "byte_end": 10,
            }
        )

    # Non-string marker label
    with pytest.raises(ValueError, match="marker_span.label"):
        MarkerSpan.from_dict(
            {
                "label": 99,
                "text": "Mohon maaf",
                "char_start": 0,
                "char_end": 10,
                "byte_start": 0,
                "byte_end": 10,
            }
        )


def test_strict_type_validation_rejects_wrong_annotation_types() -> None:
    base_ann = _sample_record()["pragmatic_annotations"]

    bad_bool_score = dict(base_ann, naturalness=True)
    with pytest.raises(ValueError, match="pragmatic_annotations.naturalness"):
        PragmaticAnnotations.from_dict(bad_bool_score)

    bad_float_score = dict(base_ann, annotation_confidence=4.5)
    with pytest.raises(ValueError, match="pragmatic_annotations.annotation_confidence"):
        PragmaticAnnotations.from_dict(bad_float_score)

    bad_directness = dict(base_ann, directness=1)
    with pytest.raises(ValueError, match="pragmatic_annotations.directness"):
        PragmaticAnnotations.from_dict(bad_directness)

    bad_notes = dict(base_ann, notes=123)
    with pytest.raises(ValueError, match="pragmatic_annotations.notes"):
        PragmaticAnnotations.from_dict(bad_notes)
