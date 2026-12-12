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

from polyweave.blt_pilot import run_e1_representational_pilot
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
