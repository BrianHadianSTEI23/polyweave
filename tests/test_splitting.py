"""Tests for zero-leakage scenario-grouped splitting and GroupKFold."""

from __future__ import annotations

from pathlib import Path

from polyweave.dataset import load_jsonl_records
from polyweave.splitting import (
    assign_grouped_splits,
    make_group_kfold,
    verify_no_split_leakage,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed" / "id_en_pragmatic_seed.jsonl"


def test_grouped_train_val_test_has_zero_leakage() -> None:
    records = load_jsonl_records(SEED_PATH)
    splits = assign_grouped_splits(records, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)

    assert set(splits.values()) == {"train", "val", "test"}
    assert verify_no_split_leakage(records, splits) == []


def test_grouped_splits_are_deterministic_for_fixed_seed() -> None:
    records = load_jsonl_records(SEED_PATH)
    s1 = assign_grouped_splits(records, seed=123)
    s2 = assign_grouped_splits(records, seed=123)
    assert s1 == s2


def test_group_kfold_has_zero_scenario_or_pair_overlap() -> None:
    records = load_jsonl_records(SEED_PATH)
    folds = make_group_kfold(records, n_folds=3, seed=42)
    assert len(folds) == 3

    seen_val_records: set[str] = set()
    for train_recs, val_recs in folds:
        train_scenarios = {r.scenario_id for r in train_recs}
        val_scenarios = {r.scenario_id for r in val_recs}
        train_pairs = {r.pair_id for r in train_recs}
        val_pairs = {r.pair_id for r in val_recs}
        train_props = {r.proposition_id for r in train_recs}
        val_props = {r.proposition_id for r in val_recs}

        assert train_scenarios.isdisjoint(val_scenarios)
        assert train_pairs.isdisjoint(val_pairs)
        assert train_props.isdisjoint(val_props)

        seen_val_records.update(r.record_id for r in val_recs)

    assert seen_val_records == {r.record_id for r in records}


def test_four_fold_group_kfold_matches_dataset_config_with_zero_leakage() -> None:
    records = load_jsonl_records(SEED_PATH)
    folds_a = make_group_kfold(records, n_folds=4, seed=42)
    folds_b = make_group_kfold(records, n_folds=4, seed=42)
    assert len(folds_a) == 4
    assert [([r.record_id for r in tr], [r.record_id for r in va]) for tr, va in folds_a] == [
        ([r.record_id for r in tr], [r.record_id for r in va]) for tr, va in folds_b
    ]

    seen_val_records: list[str] = []
    for train_recs, val_recs in folds_a:
        assert len(train_recs) > 0
        assert len(val_recs) > 0
        assert len(train_recs) + len(val_recs) == len(records)

        assert {r.scenario_id for r in train_recs}.isdisjoint({r.scenario_id for r in val_recs})
        assert {r.pair_id for r in train_recs}.isdisjoint({r.pair_id for r in val_recs})
        assert {r.proposition_id for r in train_recs}.isdisjoint(
            {r.proposition_id for r in val_recs}
        )
        assert {r.split_group for r in train_recs}.isdisjoint({r.split_group for r in val_recs})
        seen_val_records.extend(r.record_id for r in val_recs)

    assert len(seen_val_records) == len(records)
    assert set(seen_val_records) == {r.record_id for r in records}


def test_verify_no_split_leakage_detects_pair_straddling() -> None:
    records = load_jsonl_records(SEED_PATH)
    splits = assign_grouped_splits(records, seed=42)
    # Deliberately break pair cohesion on the first record
    first_rec = records[0]
    splits[first_rec.record_id] = "test" if splits[first_rec.record_id] != "test" else "train"
    errors = verify_no_split_leakage(records, splits)
    assert len(errors) >= 1
    assert any("leakage" in e or "cohesion" in e for e in errors)
