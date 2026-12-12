"""Tests for Indonesian-English pair integrity and metadata consistency."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from polyweave.dataset import load_jsonl_records
from polyweave.schema import PolyWeaveRecord
from polyweave.validation import validate_records

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed" / "id_en_pragmatic_seed.jsonl"


def test_seed_pairs_are_complete_id_en_pairs() -> None:
    records = load_jsonl_records(SEED_PATH)
    by_pair: dict[str, list[PolyWeaveRecord]] = defaultdict(list)
    for rec in records:
        by_pair[rec.pair_id].append(rec)

    assert len(by_pair) >= 12
    for pair_id, members in by_pair.items():
        assert len(members) == 2, f"{pair_id} should have 2 records"
        assert {m.language for m in members} == {"id", "en"}
        assert members[0].scenario_id == members[1].scenario_id
        assert members[0].proposition_id == members[1].proposition_id
        assert members[0].speech_act == members[1].speech_act
        assert members[0].register == members[1].register
        assert members[0].social_relationship == members[1].social_relationship
        assert members[0].imposition == members[1].imposition
        assert members[0].context == members[1].context


def test_validator_catches_orphan_pair() -> None:
    records = load_jsonl_records(SEED_PATH)
    # Drop one member of the first pair
    first_pair = records[0].pair_id
    broken = [r for i, r in enumerate(records) if i != 0]
    report = validate_records(broken)
    assert not report.valid
    assert any(first_pair in err and "incomplete pair" in err for err in report.errors)


def test_validator_catches_metadata_mismatch_within_pair() -> None:
    records = load_jsonl_records(SEED_PATH)
    d = records[0].to_dict()
    d["register"] = "casual" if d["register"] != "casual" else "formal"
    mutated = [PolyWeaveRecord.from_dict(d)] + records[1:]
    report = validate_records(mutated)
    assert not report.valid
    assert any("mismatch on 'register'" in err for err in report.errors)


def test_validator_catches_duplicate_language_in_pair() -> None:
    records = load_jsonl_records(SEED_PATH)
    # Mutate second record in pair 0 to also have the same language as first record
    d = records[1].to_dict()
    d["language"] = records[0].language
    mutated = [records[0], PolyWeaveRecord.from_dict(d)] + records[2:]
    report = validate_records(mutated)
    assert not report.valid
    assert any("duplicate language" in err for err in report.errors)
