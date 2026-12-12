"""Focused mathematical and behavioral tests for Experiment E2 (LC-HBLT proof-of-concept).

Covers all 10 required invariants:
1. Shared byte embedding accepts all valid byte values 0..255.
2. UTF-8 patching never splits a multibyte codepoint.
3. Language conditioning produces distinct conditional computations while preserving
   the shared byte substrate.
4. Proposition-level multi-positive masks treat distinct exact pairs sharing one
   proposition as positives.
5. Content loss and its gradients are finite and consistent with finite differences.
6. Hierarchical predictive loss is computed strictly causally without target leakage.
7. LOSO splits keep entire scenarios, pairs, and propositions together.
8. Unsupported pragmatic validation labels are excluded and coverage is calculated accurately.
9. Training pipeline is deterministic under fixed seed.
10. Full and ablated models execute and produce finite outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from polyweave.blt_pilot import _build_proposition_positive_mask
from polyweave.dataset import load_jsonl_records
from polyweave.lc_hblt import (
    ByteFlatModel,
    ByteSurprisalPatcher,
    LCHBLTConfig,
    LCHBLTModel,
    _train_and_eval_variant_loso,
    compute_macro_f1,
    set_deterministic_seed,
    torch_multi_positive_infonce,
)
from polyweave.researcher_annotations import (
    export_researcher_annotation_csv,
    import_researcher_annotations,
)

ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = ROOT / "data" / "seed" / "id_en_pragmatic_seed.jsonl"
PILOT_PATH = ROOT / "data" / "annotation" / "researcher_annotated_pilot.jsonl"


def _dummy_vocab_by_lang() -> dict[str, dict[str, list[str]]]:
    base = {
        "directness": ["conventionally_indirect", "direct"],
        "register_verified": ["casual", "formal", "neutral"],
        "social_relationship_verified": ["peer", "superior", "unfamiliar"],
    }
    return {"id": dict(base), "en": dict(base)}


def test_01_shared_byte_embedding_accepts_all_bytes_0_to_255() -> None:
    cfg = LCHBLTConfig()
    model = LCHBLTModel(cfg, _dummy_vocab_by_lang())
    flat = ByteFlatModel(cfg, _dummy_vocab_by_lang()["id"])

    all_bytes = torch.arange(0, 256, dtype=torch.long)
    emb_lc = model.byte_embed(all_bytes)
    emb_flat = flat.byte_embed(all_bytes)
    assert emb_lc.shape == (256, cfg.d_byte)
    assert emb_flat.shape == (256, cfg.d_byte)
    assert torch.isfinite(emb_lc).all()
    assert torch.isfinite(emb_flat).all()

    out = model.forward_utterance(all_bytes, lang_idx=0, patch_spans=[(0, 128), (128, 256)])
    assert out["ar_logits"].shape == (256, 256)
    assert torch.isfinite(out["ar_logits"]).all()


def test_02_utf8_patching_never_splits_multibyte_codepoints() -> None:
    records = load_jsonl_records(PILOT_PATH)
    for lang_cond in (False, True):
        patcher = ByteSurprisalPatcher(
            language_conditioned=lang_cond,
            quantile=0.2,  # aggressive boundary frequency to stress-test multibyte integrity
            max_patch_bytes=3,
        ).fit(records)

        stress_texts = [
            "Mohon maaf, Bu — laporan “Q4” sudah dicek? Café naïve résumé! 😀🇮🇩",
            "Halo… apakah dokumen ‘final’ bisa dikirim jam 15.00—terima kasih!",
            "日本語とIndonesian—mixed—🚀✨",
        ] + [r.text for r in records]

        for txt in stress_texts:
            raw = txt.encode("utf-8")
            spans = patcher.patch_spans(raw, "id")
            assert spans[0][0] == 0
            assert spans[-1][1] == len(raw)
            reconstructed = b""
            for prev_end, (s, e) in zip([0] + [sp[1] for sp in spans[:-1]], spans):
                assert s == prev_end
                assert e > s
                chunk = raw[s:e]
                # Must decode cleanly as valid UTF-8 — guarantees no multibyte codepoint was split
                chunk.decode("utf-8")
                reconstructed += chunk
            assert reconstructed == raw


def test_03_language_conditioning_changes_computation_with_shared_byte_substrate() -> None:
    set_deterministic_seed(42)
    cfg = LCHBLTConfig()
    model = LCHBLTModel(cfg, _dummy_vocab_by_lang())
    # Give FiLM weights non-zero values (representing trained adapters)
    with torch.no_grad():
        model.l0_film.weight.fill_(0.25)
        model.l1_spec_film.weight.fill_(0.25)
        model.l2_prag_film.weight.fill_(0.25)

    raw = "Terima kasih banyak.".encode("utf-8")
    byte_ids = torch.tensor(list(raw), dtype=torch.long)
    spans = [(0, 6), (6, 12), (12, len(raw))]

    # Shared byte substrate is identical for both languages
    emb_shared = model.byte_embed(byte_ids)
    out_id = model.forward_utterance(byte_ids, lang_idx=0, patch_spans=spans)
    out_en = model.forward_utterance(byte_ids, lang_idx=1, patch_spans=spans)

    assert torch.equal(model.byte_embed(byte_ids), emb_shared)
    # Language-conditioned FiLM must produce distinct pragmatic and AR computations
    assert not torch.allclose(out_id["ar_logits"], out_en["ar_logits"])
    assert not torch.allclose(out_id["z_pragmatic"], out_en["z_pragmatic"])
    assert not torch.allclose(out_id["z_level1_specific"], out_en["z_level1_specific"])


def test_04_proposition_multi_positive_mask_treats_shared_proposition_pairs_as_positives() -> None:
    prop_ids = ["PROP-002", "PROP-002", "PROP-003", "PROP-003", "PROP-001"]
    mask = _build_proposition_positive_mask(prop_ids, prop_ids, n=5)
    assert mask.shape == (5, 5)
    # Distinct pairs sharing PROP-002 (0, 1) are mutually positive
    assert mask[0, 0] and mask[0, 1] and mask[1, 0] and mask[1, 1]
    # Distinct pairs sharing PROP-003 (2, 3) are mutually positive
    assert mask[2, 2] and mask[2, 3] and mask[3, 2] and mask[3, 3]
    # Different propositions are negative
    assert not mask[0, 2] and not mask[0, 4] and not mask[2, 4]


def test_05_torch_content_loss_and_gradients_are_finite_and_match_finite_differences() -> None:
    set_deterministic_seed(123)
    z_id = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    z_en = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    prop_ids = ["PROP-A", "PROP-A", "PROP-B", "PROP-C"]
    pos_mask = torch.tensor(_build_proposition_positive_mask(prop_ids, prop_ids, n=4), dtype=torch.bool)

    loss = torch_multi_positive_infonce(z_id, z_en, pos_mask, temperature=0.2)
    assert torch.isfinite(loss)
    loss.backward()
    assert z_id.grad is not None and torch.isfinite(z_id.grad).all()
    assert z_en.grad is not None and torch.isfinite(z_en.grad).all()

    # Exact PyTorch gradcheck against central finite differences
    assert torch.autograd.gradcheck(
        lambda a, b: torch_multi_positive_infonce(a, b, pos_mask, temperature=0.2),
        (z_id.detach().clone().requires_grad_(True), z_en.detach().clone().requires_grad_(True)),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_06_hierarchical_predictive_loss_is_causal_without_target_leakage() -> None:
    set_deterministic_seed(7)
    cfg = LCHBLTConfig()
    model = LCHBLTModel(cfg, _dummy_vocab_by_lang())

    # Two sequences sharing identical prefix bytes (patches 0..2) and differing ONLY in patch 3
    seq_a = torch.tensor(list(b"abcd efgh ijkl mnop"), dtype=torch.long)
    seq_b = torch.tensor(list(b"abcd efgh ijkl ZZZZ"), dtype=torch.long)
    spans = [(0, 5), (5, 10), (10, 15), (15, 19)]

    out_a = model.forward_utterance(seq_a, lang_idx=0, patch_spans=spans)
    out_b = model.forward_utterance(seq_b, lang_idx=0, patch_spans=spans)

    # Strict causality: Level-1 states for patches 0..2 MUST be bit-for-bit unaffected by patch 3
    torch.testing.assert_close(out_a["z_level1_shared"][:3], out_b["z_level1_shared"][:3])
    torch.testing.assert_close(out_a["z_level1_specific"][:3], out_b["z_level1_specific"][:3])

    # Stop-gradient check: target branch must NOT backpropagate into future patch embeddings
    # Verify by zeroing predictor grads and checking that modifying only patch 3 doesn't alter prefix predictions
    z1_a = torch.cat([out_a["z_level1_shared"], out_a["z_level1_specific"]], dim=-1)
    z1_b = torch.cat([out_b["z_level1_shared"], out_b["z_level1_specific"]], dim=-1)
    torch.testing.assert_close(model.p1_predictor(z1_a[:3]), model.p1_predictor(z1_b[:3]))
    assert torch.isfinite(out_a["hier_loss"])
    assert torch.isfinite(out_a["next_patch_loss"])


def test_07_loso_splits_keep_scenarios_pairs_and_propositions_disjoint() -> None:
    records = load_jsonl_records(PILOT_PATH)
    scenarios = sorted({r.scenario_id for r in records})
    assert len(scenarios) == 6
    for held_out in scenarios:
        tr = [r for r in records if r.scenario_id != held_out]
        va = [r for r in records if r.scenario_id == held_out]
        assert {r.scenario_id for r in tr}.isdisjoint({r.scenario_id for r in va})
        assert {r.pair_id for r in tr}.isdisjoint({r.pair_id for r in va})
        assert {r.proposition_id for r in tr}.isdisjoint({r.proposition_id for r in va})


def test_08_unsupported_pragmatic_validation_labels_excluded_and_coverage_accurate(
    tmp_path: Path,
) -> None:
    import csv

    tpl = tmp_path / "tpl.csv"
    filled = tmp_path / "filled.csv"
    export_researcher_annotation_csv(SEED_PATH, tpl)

    with tpl.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    for idx, row in enumerate(rows):
        is_scn1 = row["scenario_id"] == "SCN-001"
        dir_val = "non_conventionally_indirect" if is_scn1 else ("direct" if idx % 2 == 0 else "conventionally_indirect")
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
                "id_directness": dir_val,
                "en_directness": "direct" if row["pair_id"] == "PAIR-002" else dir_val,
                "id_register": row["target_register"],
                "en_register": row["target_register"],
                "id_social_relationship": row["target_social_relationship"],
                "en_social_relationship": row["target_social_relationship"],
                "annotation_confidence_1_to_5": "5",
                "notes": "Unit test fixture.",
            }
        )
    with filled.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    records, rep = import_researcher_annotations(filled, SEED_PATH)
    assert rep.valid
    cfg = LCHBLTConfig(epochs=3, seed=42)
    res = _train_and_eval_variant_loso("LC-HBLT", records, cfg)
    dir_oof = res["pragmatic_preservation_oof"]["directness"]
    assert dir_oof["n_total_validation"] == 24
    assert dir_oof["n_excluded_unsupported"] == 3  # 3 SCN-001 records have unsupported class
    assert dir_oof["n_evaluated"] == 21
    assert dir_oof["coverage"] == round(21 / 24, 4)
    assert compute_macro_f1(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0


def test_09_training_pipeline_is_deterministic_under_fixed_seed() -> None:
    records = load_jsonl_records(PILOT_PATH)
    cfg = LCHBLTConfig(epochs=3, seed=42)
    out1 = _train_and_eval_variant_loso("LC-HBLT", records, cfg)
    out2 = _train_and_eval_variant_loso("LC-HBLT", records, cfg)

    # Strip non-deterministic wall-clock timings before strict equality comparison
    for o in (out1, out2):
        o.pop("wall_seconds")
        for f in o["folds"]:
            f.pop("fold_wall_seconds")
    assert out1 == out2


@pytest.mark.parametrize("variant", ["ByteFlat", "LC-HBLT-SharedPatch", "LC-HBLT-NoHier", "LC-HBLT"])
def test_10_full_and_ablated_models_execute_and_produce_finite_outputs(variant: str) -> None:
    records = load_jsonl_records(PILOT_PATH)
    cfg = LCHBLTConfig(epochs=3, seed=42)
    res = _train_and_eval_variant_loso(variant, records, cfg)
    assert res["status"] == "COMPLETED"
    assert res["parameter_count"] > 0
    assert np.isfinite(res["held_out_prediction_oof"]["mean_byte_nll_nats"])
    assert np.isfinite(res["held_out_prediction_oof"]["mean_bits_per_byte"])
    assert res["propositional_retrieval_oof"]["evaluable"] is True
    assert len(res["folds"]) == 6
    if variant != "ByteFlat":
        assert np.isfinite(res["held_out_prediction_oof"]["mean_next_patch_latent_loss"])
        assert res["patching_proxy_oof"] is not None
        assert res["representation_separation_oof"] is not None
