"""Zero-leakage scenario-grouped and pair-cohesive dataset splitting utilities."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable

from .schema import PolyWeaveRecord


def _collect_group_map(records: Iterable[PolyWeaveRecord]) -> dict[str, list[PolyWeaveRecord]]:
    groups: dict[str, list[PolyWeaveRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.split_group].append(rec)
    return dict(groups)


def assign_grouped_splits(
    records: list[PolyWeaveRecord],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, str]:
    """Assign each `record_id` to `train`, `val`, or `test` grouped strictly by `split_group`.

    All records sharing a `split_group` (and therefore `scenario_id` and `pair_id`)
    are guaranteed to land in the exact same split.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")
    if any(r < 0.0 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Split ratios must be non-negative")

    groups = _collect_group_map(records)
    group_ids = sorted(groups.keys())
    n_groups = len(group_ids)
    if n_groups < 3:
        raise ValueError(
            f"Need at least 3 distinct split_groups for train/val/test split, got {n_groups}"
        )

    rng = random.Random(seed)
    shuffled = list(group_ids)
    rng.shuffle(shuffled)

    n_val = max(1, round(n_groups * val_ratio)) if val_ratio > 0 else 0
    n_test = max(1, round(n_groups * test_ratio)) if test_ratio > 0 else 0
    n_train = n_groups - n_val - n_test
    if n_train < 1:
        raise ValueError(
            f"Split ratios ({train_ratio}, {val_ratio}, {test_ratio}) leave fewer than 1 train group "
            f"for {n_groups} groups"
        )

    train_groups = set(shuffled[:n_train])
    val_groups = set(shuffled[n_train : n_train + n_val])
    test_groups = set(shuffled[n_train + n_val :])

    assignments: dict[str, str] = {}
    for rec in records:
        if rec.split_group in train_groups:
            assignments[rec.record_id] = "train"
        elif rec.split_group in val_groups:
            assignments[rec.record_id] = "val"
        elif rec.split_group in test_groups:
            assignments[rec.record_id] = "test"
        else:  # pragma: no cover - defensive
            raise RuntimeError(f"Unassigned split_group: {rec.split_group}")

    errors = verify_no_split_leakage(records, assignments)
    if errors:
        raise RuntimeError(f"Internal split leakage violation: {errors}")
    return assignments


def make_group_kfold(
    records: list[PolyWeaveRecord],
    n_folds: int = 3,
    seed: int = 42,
) -> list[tuple[list[PolyWeaveRecord], list[PolyWeaveRecord]]]:
    """Create deterministic scenario-grouped K-fold `(train_records, val_records)` splits."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    groups = _collect_group_map(records)
    group_ids = sorted(groups.keys())
    if len(group_ids) < n_folds:
        raise ValueError(
            f"Cannot form {n_folds} folds from only {len(group_ids)} distinct split_groups"
        )

    rng = random.Random(seed)
    shuffled = list(group_ids)
    rng.shuffle(shuffled)
    # Sort descending by group size for balanced fold allocation while preserving deterministic tie-break
    shuffled.sort(key=lambda g: len(groups[g]), reverse=True)

    fold_buckets: list[set[str]] = [set() for _ in range(n_folds)]
    fold_sizes: list[int] = [0] * n_folds
    for gid in shuffled:
        target_fold = min(range(n_folds), key=lambda idx: fold_sizes[idx])
        fold_buckets[target_fold].add(gid)
        fold_sizes[target_fold] += len(groups[gid])

    folds: list[tuple[list[PolyWeaveRecord], list[PolyWeaveRecord]]] = []
    for val_groups in fold_buckets:
        val_recs = [r for r in records if r.split_group in val_groups]
        train_recs = [r for r in records if r.split_group not in val_groups]
        fold_map = {r.record_id: "train" for r in train_recs}
        fold_map.update({r.record_id: "val" for r in val_recs})
        errors = verify_no_split_leakage(records, fold_map)
        if errors:
            raise RuntimeError(f"GroupKFold leakage violation: {errors}")
        folds.append((train_recs, val_recs))
    return folds


def verify_no_split_leakage(
    records: list[PolyWeaveRecord],
    split_assignments: dict[str, str],
) -> list[str]:
    """Verify zero leakage of `split_group`, `scenario_id`, and `pair_id` across splits."""
    errors: list[str] = []
    group_splits: dict[str, set[str]] = defaultdict(set)
    scenario_splits: dict[str, set[str]] = defaultdict(set)
    pair_splits: dict[str, set[str]] = defaultdict(set)
    prop_splits: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        if rec.record_id not in split_assignments:
            errors.append(f"Record '{rec.record_id}' is missing from split_assignments")
            continue
        split_name = split_assignments[rec.record_id]
        group_splits[rec.split_group].add(split_name)
        scenario_splits[rec.scenario_id].add(split_name)
        pair_splits[rec.pair_id].add(split_name)
        prop_splits[rec.proposition_id].add(split_name)

    for gid, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            errors.append(f"split_group leakage: '{gid}' appears in multiple splits {sorted(splits)}")
    for sid, splits in sorted(scenario_splits.items()):
        if len(splits) > 1:
            errors.append(f"scenario_id leakage: '{sid}' appears in multiple splits {sorted(splits)}")
    for pid, splits in sorted(pair_splits.items()):
        if len(splits) > 1:
            errors.append(f"pair_id cohesion violation: '{pid}' straddles splits {sorted(splits)}")
    for prop_id, splits in sorted(prop_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"proposition_id leakage: '{prop_id}' appears in multiple splits {sorted(splits)}"
            )
    return errors
