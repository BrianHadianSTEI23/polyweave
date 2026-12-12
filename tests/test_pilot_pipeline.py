"""Focused software-integrity tests for the BLT-1B pilot annotation importer,
researcher pilot eligibility gate, and E1 LOSO evaluation runner.

NOTE: Any synthetic feature matrices or fixture annotations below verify code
correctness only and are NEVER linguistic or empirical results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from polyweave.blt_pilot import (
    _evaluate_fold_retrieval_queries,
    _fit_linear_alignment_projection,
    _symmetric_infonce_loss_and_grad,
    run_e1_representational_pilot,
)
from polyweave.dataset import load_jsonl_records
from polyweave.researcher_annotations import (
    export_researcher_annotation_csv,
    import_researcher_annotations,
)
from polyweave.validation import (
    check_researcher_pilot_alignment_eligibility,
    get_eligible_alignment_pairs,
    get_researcher_pilot_alignment_pairs,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed" / "id_en_pragmatic_seed.jsonl"


def _fill_csv_from_template(
    template_csv: Path,
    dest_csv: Path,
    overrides_by_pair: dict[str, dict[str, str]] | None = None,
) -> None:
    overrides_by_pair = overrides_by_pair or {}
    with template_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for row in rows:
        pid = row["pair_id"]
        row.update(
            {
                "pair_propositional_equivalence": "exact",
                "id_text_acceptability": "acceptable",
                "id_corrected_text": "",
                "en_text_acceptability": "acceptable",
                "en_corrected_text": "",
                "id_speech_act_preservation": "preserved",
                "en_speech_act_preservation": "preserved",
                "id_naturalness_1_to_5": "5",
                "en_naturalness_1_to_5": "5",
                "id_pragmatic_appropriateness_1_to_5": "5",
                "en_pragmatic_appropriateness_1_to_5": "5",
                "id_directness": "conventionally_indirect",
                "en_directness": "direct",
                "id_register": row["target_register"],
                "en_register": row["target_register"],
                "id_social_relationship": row["target_social_relationship"],
                "en_social_relationship": row["target_social_relationship"],
                "annotation_confidence_1_to_5": "5",
                "notes": "Synthetic unit-test fixture annotation.",
            }
        )
        if pid in overrides_by_pair:
            row.update(overrides_by_pair[pid])

    with dest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_export_import_researcher_annotations_and_pilot_gate(tmp_path: Path) -> None:
    tpl = tmp_path / "template.csv"
    filled = tmp_path / "filled.csv"
    out_jsonl = tmp_path / "pilot.jsonl"

    assert export_researcher_annotation_csv(SEED_PATH, tpl) == 12

    # Mark 10 pairs exact, 1 partial, 1 non_equivalent, and revise text on PAIR-001
    _fill_csv_from_template(
        tpl,
        filled,
        overrides_by_pair={
            "PAIR-001": {
                "id_text_acceptability": "needs_revision",
                "id_corrected_text": "Selamat siang, Bu — mohon izin bertanya apakah tenggat laporan “Q4” bisa diperpanjang hingga Rabu sore?",
            },
            "PAIR-002": {"pair_propositional_equivalence": "partial"},
            "PAIR-003": {"pair_propositional_equivalence": "non_equivalent"},
        },
    )

    records, report = import_researcher_annotations(filled, SEED_PATH, out_jsonl)
    assert report.valid, f"Import failed unexpectedly: {report.to_dict()}"
    assert len(records) == 24
    assert out_jsonl.exists()

    # Researcher annotations MUST be human_reviewed_single (never independently_adjudicated)
    assert all(r.native_review_status == "human_reviewed_single" for r in records)
    # Canonical independently adjudicated gate MUST remain unchanged and admit 0 pairs
    assert get_eligible_alignment_pairs(records) == []
    assert report.canonical_adjudicated_eligible_pairs == 0
    # Researcher pilot gate admits only the 10 exact pairs, excluding partial & non_equivalent
    pilot_pairs = get_researcher_pilot_alignment_pairs(records)
    assert len(pilot_pairs) == 10
    assert report.pilot_alignment_eligible_pairs == 10
    pilot_pair_ids = {p[0].pair_id for p in pilot_pairs}
    assert "PAIR-002" not in pilot_pair_ids
    assert "PAIR-003" not in pilot_pair_ids

    # Revised text provenance retains original seed text
    pair1_id = next(r for r in records if r.pair_id == "PAIR-001" and r.language == "id")
    notes_meta = json.loads(pair1_id.pragmatic_annotations.notes)
    assert notes_meta["text_revised_by_researcher"] is True
    assert notes_meta["original_seed_text"] != pair1_id.text


def test_importer_rejects_invalid_enums_and_missing_fields_without_silent_repair(
    tmp_path: Path,
) -> None:
    tpl = tmp_path / "template.csv"
    broken = tmp_path / "broken.csv"
    export_researcher_annotation_csv(SEED_PATH, tpl)
    _fill_csv_from_template(
        tpl,
        broken,
        overrides_by_pair={
            "PAIR-004": {
                "pair_propositional_equivalence": "mostly_exact",  # invalid enum
                "id_naturalness_1_to_5": "7",  # out of range
                "id_text_acceptability": "needs_revision",  # missing corrected text
                "id_corrected_text": "",
            }
        },
    )

    records, report = import_researcher_annotations(broken, SEED_PATH, tmp_path / "should_not_exist.jsonl")
    assert not report.valid
    assert records == []
    assert not (tmp_path / "should_not_exist.jsonl").exists()
    assert len(report.row_errors) == 1
    assert report.row_errors[0]["pair_id"] == "PAIR-004"
    err_text = " ".join(report.row_errors[0]["errors"])
    assert "mostly_exact" in err_text
    assert "Out-of-range score" in err_text
    assert "requires non-empty id_corrected_text" in err_text


def test_provisional_seed_rejected_by_pilot_gate_and_e1_runner() -> None:
    seed_records = load_jsonl_records(SEED_PATH)
    assert get_researcher_pilot_alignment_pairs(seed_records) == []
    assert not check_researcher_pilot_alignment_eligibility(seed_records[:2]).eligible

    rng = np.random.default_rng(0)
    fake_feats = {r.record_id: rng.normal(size=(16,)) for r in seed_records}
    res = run_e1_representational_pilot(seed_records, fake_feats, proj_dim=8, seed=42)
    assert res["status"] == "AWAITING_RESEARCHER_ANNOTATIONS"
    assert res["executed"] is False


def test_e1_loso_runner_executes_c0_c1_c2_with_controls_on_synthetic_fixture(
    tmp_path: Path,
) -> None:
    tpl = tmp_path / "template.csv"
    filled = tmp_path / "filled.csv"
    export_researcher_annotation_csv(SEED_PATH, tpl)
    _fill_csv_from_template(tpl, filled)
    records, rep = import_researcher_annotations(filled, SEED_PATH)
    assert rep.valid

    rng = np.random.default_rng(7)
    feats = {r.record_id: rng.normal(size=(24,)).astype(np.float32) for r in records}

    out1 = run_e1_representational_pilot(records, feats, proj_dim=8, seed=42)
    out2 = run_e1_representational_pilot(records, feats, proj_dim=8, seed=42)
    assert out1["status"] == "COMPLETED_PILOT_EVALUATION"
    assert out1["executed"] is True
    assert out1 == out2  # strict seed determinism
    assert set(out1["configurations"].keys()) == {"C0", "C1", "C2"}
    assert out1["sample_counts"]["pilot_exact_alignment_pairs"] == 12
    assert out1["sample_counts"]["canonical_independently_adjudicated_pairs"] == 0
    for cfg in ("C0", "C1", "C2"):
        assert len(out1["configurations"][cfg]["folds"]) == 6  # 6-scenario LOSO
        assert out1["configurations"][cfg]["propositional_retrieval_oof"]["evaluable"] is True
        assert out1["configurations"][cfg]["shuffled_pair_control_oof"]["evaluable"] is True


def test_import_colab_outputs_extracts_verifies_and_cleans_notebook_bundle(
    tmp_path: Path,
) -> None:
    import base64
    import hashlib
    import io
    import importlib.util
    import zipfile

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "import_colab_outputs.py"
    spec = importlib.util.spec_from_file_location("import_colab_outputs", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bench_bytes = json.dumps(
        {
            "status": "COMPLETED_FROZEN_BLT1B_INFERENCE",
            "inference_executed": True,
            "official_model_used": "facebook/blt-1b",
            "model_substituted": False,
            "peak_vram_allocated_mib": 19200.0,
        }
    ).encode("utf-8")
    exp_bytes = json.dumps(
        {"status": "COMPLETED_PILOT_EVALUATION", "executed": True, "sample_counts": {"total_records": 24}}
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("inference_benchmark.json", bench_bytes)
        zf.writestr("experiment_results.json", exp_bytes)
    raw_zip = buf.getvalue()

    bundle = {
        "zip_sha256": hashlib.sha256(raw_zip).hexdigest(),
        "files_sha256": {
            "inference_benchmark.json": hashlib.sha256(bench_bytes).hexdigest(),
            "experiment_results.json": hashlib.sha256(exp_bytes).hexdigest(),
        },
        "zip_base64": base64.b64encode(raw_zip).decode("ascii"),
    }
    nb_file = tmp_path / "test_nb.ipynb"
    nb_file.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["print('bundle')"],
                        "outputs": [
                            {
                                "output_type": "stream",
                                "name": "stdout",
                                "text": [
                                    "===POLYWEAVE_ARTIFACT_BUNDLE_BEGIN===\n",
                                    json.dumps(bundle) + "\n",
                                    "===POLYWEAVE_ARTIFACT_BUNDLE_END===\n",
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    dest = tmp_path / "local_out"
    summary = mod.extract_bundle_from_notebook(nb_file, dest, clean_notebook_outputs=True)
    assert summary["notebook_outputs_cleaned"] is True
    assert (dest / "inference_benchmark.json").read_bytes() == bench_bytes
    assert (dest / "experiment_results.json").read_bytes() == exp_bytes
    assert summary["integrity_audit"]["official_model_used"] == "facebook/blt-1b"
    assert "POLYWEAVE_ARTIFACT_BUNDLE_BEGIN" not in nb_file.read_text(encoding="utf-8")


def test_symmetric_infonce_analytical_gradient_matches_central_finite_differences() -> None:
    """Fix A regression test: analytical dL/dW (with L2-norm Jacobian) matches central finite differences."""
    rng = np.random.default_rng(12345)
    x_id = rng.normal(0.0, 1.3, size=(4, 5)).astype(np.float64)
    x_en = rng.normal(0.0, 0.9, size=(4, 5)).astype(np.float64)
    w = rng.normal(0.0, 0.7, size=(5, 3)).astype(np.float64)
    temperature = 0.2
    eps_fd = 1e-6

    for l2_reg in (0.0, 0.01, 0.35):
        loss_0, grad_analytic = _symmetric_infonce_loss_and_grad(
            x_id=x_id,
            x_en=x_en,
            w=w,
            l2_reg=l2_reg,
            temperature=temperature,
        )
        assert np.isfinite(loss_0)

        grad_numeric = np.zeros_like(w)
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                w_plus = w.copy()
                w_minus = w.copy()
                w_plus[i, j] += eps_fd
                w_minus[i, j] -= eps_fd
                loss_plus, _ = _symmetric_infonce_loss_and_grad(
                    x_id=x_id, x_en=x_en, w=w_plus, l2_reg=l2_reg, temperature=temperature
                )
                loss_minus, _ = _symmetric_infonce_loss_and_grad(
                    x_id=x_id, x_en=x_en, w=w_minus, l2_reg=l2_reg, temperature=temperature
                )
                grad_numeric[i, j] = (loss_plus - loss_minus) / (2.0 * eps_fd)

        np.testing.assert_allclose(grad_analytic, grad_numeric, rtol=1e-5, atol=1e-7)

    # Explicitly verify regularization term contribution: d(0.5 * lambda * ||W||_F^2)/dW == lambda * W
    _, g_no_reg = _symmetric_infonce_loss_and_grad(x_id, x_en, w, l2_reg=0.0, temperature=temperature)
    _, g_with_reg = _symmetric_infonce_loss_and_grad(x_id, x_en, w, l2_reg=0.25, temperature=temperature)
    np.testing.assert_allclose(g_with_reg - g_no_reg, 0.25 * w, rtol=1e-12, atol=1e-12)

    # Verify scale invariance of exact L2-normalized gradient (a direct consequence of the Jacobian 1/||u||_2)
    _, g_id_scaled = _symmetric_infonce_loss_and_grad(x_id * 1.5, x_en, w, l2_reg=0.0, temperature=temperature)
    _, g_en_scaled = _symmetric_infonce_loss_and_grad(x_id, x_en * 1.5, w, l2_reg=0.0, temperature=temperature)
    np.testing.assert_allclose(g_id_scaled, g_no_reg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_en_scaled, g_no_reg, rtol=1e-12, atol=1e-12)

    # Verify both Indonesian and English directional contributions individually affect the gradient
    x_id_mod = x_id.copy()
    x_id_mod[0, 0] += 0.4
    x_en_mod = x_en.copy()
    x_en_mod[0, 0] += 0.4
    _, g_id_mod = _symmetric_infonce_loss_and_grad(x_id_mod, x_en, w, l2_reg=0.0, temperature=temperature)
    _, g_en_mod = _symmetric_infonce_loss_and_grad(x_id, x_en_mod, w, l2_reg=0.0, temperature=temperature)
    assert not np.allclose(g_id_mod, g_no_reg)
    assert not np.allclose(g_en_mod, g_no_reg)

    # Verify optimization with the corrected gradient reduces the scalar objective
    w_init = np.random.default_rng(42).normal(0.0, 1.0 / np.sqrt(x_id.shape[1]), size=(5, 3))
    loss_before, _ = _symmetric_infonce_loss_and_grad(x_id, x_en, w_init, l2_reg=0.01, temperature=0.2)
    w_fit = _fit_linear_alignment_projection(x_id, x_en, proj_dim=3, seed=42, steps=50, lr=0.05, l2_reg=0.01, temperature=0.2)
    loss_after, _ = _symmetric_infonce_loss_and_grad(x_id, x_en, w_fit, l2_reg=0.01, temperature=0.2)
    assert loss_after < loss_before


def test_loso_retrieval_uses_single_fold_projection_for_full_candidate_bank(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Fix B regression test: each held-out query must be scored against all candidates
    transformed by that SAME fold's projection matrix, never mixing projection spaces across folds.
    """
    import polyweave.blt_pilot as blt_pilot_mod

    tpl = tmp_path / "template.csv"
    filled = tmp_path / "filled.csv"
    export_researcher_annotation_csv(SEED_PATH, tpl)
    _fill_csv_from_template(tpl, filled)
    records, rep = import_researcher_annotations(filled, SEED_PATH)
    assert rep.valid

    # Keep 2 scenarios (4 exact pairs = 8 records) in an 8-dimensional feature space
    subset = [r for r in records if r.scenario_id in ("SCN-001", "SCN-002")]
    pairs = sorted(get_researcher_pilot_alignment_pairs(subset), key=lambda p: p[0].pair_id)
    assert len(pairs) == 4  # PAIR-001, PAIR-002 (SCN-001); PAIR-003, PAIR-004 (SCN-002)

    # Construct raw features where:
    # - True pairs (ID, EN) have cosine 0.80 within any single orthogonal projection space.
    # - Cross-scenario pairs (PAIR-001 vs PAIR-003, PAIR-002 vs PAIR-004) are exact negatives of each other's
    #   opposite side: cos(q_1, -en_3) = +1.0 and cos(-q_3, +en_1) = +1.0.
    # If Fold 0 uses W = +I and Fold 1 uses W = -I:
    # - Correct single-fold projection yields true cos = +0.80 > wrong cos = -1.0 -> R@1 = 1.0.
    # - Buggy mixed-fold concatenation yields wrong cos = +1.0 > true cos = +0.80 -> R@1 = 0.0!
    d = 8
    base_vecs = {
        "PAIR-001": (
            np.array([0.8, 0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([1.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        ),
        "PAIR-002": (
            np.array([0, 0, 0.8, 0.6, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, 1.0, 0.0, 0, 0, 0, 0], dtype=np.float64),
        ),
        "PAIR-003": (
            np.array([-1.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([-0.8, -0.6, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        ),
        "PAIR-004": (
            np.array([0, 0, -1.0, 0.0, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, -0.8, -0.6, 0, 0, 0, 0], dtype=np.float64),
        ),
    }
    feats: dict[str, np.ndarray] = {}
    for id_rec, en_rec in pairs:
        v_id, v_en = base_vecs[id_rec.pair_id]
        feats[id_rec.record_id] = v_id.astype(np.float32)
        feats[en_rec.record_id] = v_en.astype(np.float32)

    # Deliberately return +I for fold 0 (seed=42) and -I for fold 1 (seed=43)
    def fake_fit_proj(x_id, x_en, proj_dim, seed, **kwargs):
        fold_idx = (seed - 500 - 42) if seed >= 500 else (seed - 42)
        sign = 1.0 if (fold_idx % 2 == 0) else -1.0
        return sign * np.eye(d, proj_dim, dtype=np.float64)

    monkeypatch.setattr(blt_pilot_mod, "_fit_linear_alignment_projection", fake_fit_proj)

    # Control check: prove that buggy cross-fold embedding mixing would get R@1 == 0.0 on this fixture
    z_id_mixed = np.stack([feats[p[0].record_id] * (1.0 if i < 2 else -1.0) for i, p in enumerate(pairs)])
    z_en_mixed = np.stack([feats[p[1].record_id] * (1.0 if i < 2 else -1.0) for i, p in enumerate(pairs)])
    sim_mixed = (z_id_mixed / np.linalg.norm(z_id_mixed, axis=1, keepdims=True)) @ (
        z_en_mixed / np.linalg.norm(z_en_mixed, axis=1, keepdims=True)
    ).T
    mixed_r1 = sum(1 for i in range(4) if int(np.argmax(sim_mixed[i])) == i) / 4.0
    assert mixed_r1 == 0.0, "Fixture sanity check failed: mixed-fold retrieval must fail with R@1 == 0.0"

    # Now run the real E1 runner — with fold-consistent projection, C0 and C1 (proj_dim=8) MUST get R@1 == 1.0!
    out = run_e1_representational_pilot(subset, feats, proj_dim=8, seed=42)
    assert out["status"] == "COMPLETED_PILOT_EVALUATION"
    for cfg in ("C0", "C1"):
        ret = out["configurations"][cfg]["propositional_retrieval_oof"]
        assert ret["evaluable"] is True
        assert ret["candidate_bank_size"] == 4
        assert ret["recall_at_1"] == 1.0
        assert ret["mrr"] == 1.0
        assert ret["mean_pos_cosine"] >= 0.79

    # Also verify direct helper behavior with a single fold matrix
    x_cand = np.stack([feats[p[1].record_id] for p in pairs]).astype(np.float64)
    cand_ids = [p[0].pair_id for p in pairs]
    q_res = _evaluate_fold_retrieval_queries(
        x_query_id=np.stack([feats[pairs[0][0].record_id]]).astype(np.float64),
        query_pair_ids=[pairs[0][0].pair_id],
        x_cand_en=x_cand,
        cand_pair_ids=cand_ids,
        w_proj=-np.eye(d, dtype=np.float64),
    )
    assert len(q_res) == 1 and q_res[0]["rank"] == 1

    # Verify explicit separated hyperparameter metadata
    hp = out["hyperparameters"]
    assert hp["alignment_projection"]["l2_reg"] == 0.01
    assert hp["alignment_projection"]["steps"] == 120
    assert hp["alignment_projection"]["lr"] == 0.05
    assert hp["alignment_projection"]["temperature"] == 0.2
    assert hp["pragmatic_ridge_classifier"]["l2_reg"] == 1.0
