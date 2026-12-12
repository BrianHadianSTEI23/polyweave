"""Regression tests for strict pair-level L_content alignment eligibility and annotation consistency.

All fixtures below are synthetic unit-test objects verifying software integrity
(NOT human-validated linguistic evidence).
"""

from __future__ import annotations

from pathlib import Path

from polyweave.dataset import load_jsonl_records
from polyweave.schema import PolyWeaveRecord
from polyweave.validation import (
    check_pair_alignment_eligibility,
    evaluate_alignment_eligibility,
    get_eligible_alignment_pairs,
    validate_records,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed" / "id_en_pragmatic_seed.jsonl"


def _adjudicated_pair(
    id_overrides: dict | None = None,
    en_overrides: dict | None = None,
    id_ann_overrides: dict | None = None,
    en_ann_overrides: dict | None = None,
) -> list[PolyWeaveRecord]:
    id_ann = {
        "propositional_equivalence": "exact",
        "speech_act_preservation": "preserved",
        "naturalness": 5,
        "pragmatic_appropriateness": 5,
        "directness": "conventionally_indirect",
        "register_verified": "formal",
        "social_relationship_verified": "superior",
        "annotation_confidence": 5,
        "marker_spans": [],
        "notes": "Synthetic unit-test fixture.",
    }
    en_ann = dict(id_ann)
    if id_ann_overrides:
        id_ann.update(id_ann_overrides)
    if en_ann_overrides:
        en_ann.update(en_ann_overrides)

    rec_id = {
        "record_id": "SYN-ID-01",
        "scenario_id": "SYN-SCN-01",
        "pair_id": "SYN-PAIR-01",
        "language": "id",
        "text": "Mohon maaf, Pak — saya belum bisa hadir.",
        "proposition_id": "SYN-PROP-01",
        "speech_act": "refusal",
        "register": "formal",
        "social_relationship": "superior",
        "imposition": "medium",
        "context": "professional",
        "pragmatic_annotations": id_ann,
        "equivalence_status": "verified_propositional_equivalent",
        "native_review_status": "independently_adjudicated",
        "source": "synthetic_unit_test_fixture",
        "license": "CC-BY-4.0",
        "split_group": "SYN-SCN-01",
    }
    rec_en = {
        "record_id": "SYN-EN-01",
        "scenario_id": "SYN-SCN-01",
        "pair_id": "SYN-PAIR-01",
        "language": "en",
        "text": "I apologize, I will not be able to attend.",
        "proposition_id": "SYN-PROP-01",
        "speech_act": "refusal",
        "register": "formal",
        "social_relationship": "superior",
        "imposition": "medium",
        "context": "professional",
        "pragmatic_annotations": en_ann,
        "equivalence_status": "verified_propositional_equivalent",
        "native_review_status": "independently_adjudicated",
        "source": "synthetic_unit_test_fixture",
        "license": "CC-BY-4.0",
        "split_group": "SYN-SCN-01",
    }
    if id_overrides:
        rec_id.update(id_overrides)
    if en_overrides:
        rec_en.update(en_overrides)
    return [PolyWeaveRecord.from_dict(rec_id), PolyWeaveRecord.from_dict(rec_en)]


def test_valid_independently_adjudicated_pair_is_eligible() -> None:
    pair = _adjudicated_pair()
    report = validate_records(pair)
    assert report.valid, f"Unexpected validation errors: {report.errors}"

    verdict = check_pair_alignment_eligibility(pair)
    assert verdict.eligible
    assert verdict.reasons == ()

    eligible = get_eligible_alignment_pairs(pair)
    assert len(eligible) == 1
    assert eligible[0][0].language == "id"
    assert eligible[0][1].language == "en"


def test_provisional_seed_pairs_are_all_ineligible_for_alignment() -> None:
    records = load_jsonl_records(SEED_PATH)
    verdicts = evaluate_alignment_eligibility(records)
    assert len(verdicts) == 12
    assert all(not v.eligible for v in verdicts.values())
    assert get_eligible_alignment_pairs(records) == []


def test_single_annotator_pair_is_ineligible_and_cannot_claim_verified_equivalence() -> None:
    # Even when structurally valid with candidate status, single-annotator review is ineligible
    pair_candidate = _adjudicated_pair(
        id_overrides={
            "native_review_status": "human_reviewed_single",
            "equivalence_status": "candidate_propositional_equivalent",
        },
        en_overrides={
            "native_review_status": "human_reviewed_single",
            "equivalence_status": "candidate_propositional_equivalent",
        },
    )
    assert validate_records(pair_candidate).valid
    verdict = check_pair_alignment_eligibility(pair_candidate)
    assert not verdict.eligible
    assert get_eligible_alignment_pairs(pair_candidate) == []

    # Claiming verified_propositional_equivalent without independent adjudication must fail validation
    pair_invalid = _adjudicated_pair(
        id_overrides={"native_review_status": "human_reviewed_single"},
        en_overrides={"native_review_status": "human_reviewed_single"},
    )
    report = validate_records(pair_invalid)
    assert not report.valid
    assert any("requires native_review_status='independently_adjudicated'" in e for e in report.errors)
    assert not check_pair_alignment_eligibility(pair_invalid).eligible


def test_asymmetric_review_status_pair_is_rejected() -> None:
    pair = _adjudicated_pair(
        en_overrides={
            "native_review_status": "human_reviewed_single",
            "equivalence_status": "candidate_propositional_equivalent",
        }
    )
    report = validate_records(pair)
    assert not report.valid
    assert any("asymmetric verified_propositional_equivalent" in e for e in report.errors)

    verdict = check_pair_alignment_eligibility(pair)
    assert not verdict.eligible
    assert get_eligible_alignment_pairs(pair) == []


def test_pair_with_one_non_equivalent_side_is_rejected() -> None:
    pair = _adjudicated_pair(
        en_overrides={"equivalence_status": "non_equivalent"},
        en_ann_overrides={"propositional_equivalence": "non_equivalent"},
    )
    report = validate_records(pair)
    assert not report.valid
    verdict = check_pair_alignment_eligibility(pair)
    assert not verdict.eligible
    assert get_eligible_alignment_pairs(pair) == []


def test_verified_status_disagreeing_with_partial_or_non_equivalent_annotation_is_rejected() -> None:
    pair_partial = _adjudicated_pair(
        id_ann_overrides={"propositional_equivalence": "partial"},
        en_ann_overrides={"propositional_equivalence": "partial"},
    )
    rep_partial = validate_records(pair_partial)
    assert not rep_partial.valid
    assert any("annotation/status inconsistency" in e for e in rep_partial.errors)
    assert not check_pair_alignment_eligibility(pair_partial).eligible

    pair_non_equiv = _adjudicated_pair(
        id_ann_overrides={"propositional_equivalence": "non_equivalent"},
        en_ann_overrides={"propositional_equivalence": "non_equivalent"},
    )
    rep_non_equiv = validate_records(pair_non_equiv)
    assert not rep_non_equiv.valid
    assert any("annotation/status inconsistency" in e for e in rep_non_equiv.errors)
    assert not check_pair_alignment_eligibility(pair_non_equiv).eligible


def test_pair_with_missing_member_is_ineligible() -> None:
    pair = _adjudicated_pair()
    single_member = [pair[0]]
    verdict = check_pair_alignment_eligibility(single_member)
    assert not verdict.eligible
    assert any("Expected exactly 2 records" in r for r in verdict.reasons)
    assert get_eligible_alignment_pairs(single_member) == []


def test_pair_with_proposition_mismatch_is_ineligible() -> None:
    pair = _adjudicated_pair(en_overrides={"proposition_id": "SYN-PROP-DIFFERENT"})
    report = validate_records(pair)
    assert not report.valid
    verdict = check_pair_alignment_eligibility(pair)
    assert not verdict.eligible
    assert any("proposition_id" in r for r in verdict.reasons)
    assert get_eligible_alignment_pairs(pair) == []
