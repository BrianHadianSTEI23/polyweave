"""Unit and methodological regression tests for Experiment E3 (Pretrained-BLT-Backed LC-HBLT)."""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from polyweave.blt_lc_hblt import (
    BLTLCHBLTSidecar,
    E3_CONDITIONS,
    E3SidecarConfig,
    PretrainedBLTWithLCHBLTSidecar,
    load_blt_patch_sequence_cache,
    run_e3_blt_lc_hblt_evaluation,
    save_blt_patch_sequence_cache,
    summarize_native_blt_patching,
)
from polyweave.blt_pilot import (
    OFFICIAL_BLT_GITHUB,
    OFFICIAL_BLT_REPO,
    OFFICIAL_ENTROPY_REPO,
    _build_proposition_positive_mask,
)
from polyweave.dataset import load_jsonl_records
from polyweave.lc_hblt import set_deterministic_seed, torch_multi_positive_infonce
from polyweave.validation import get_eligible_alignment_pairs, get_researcher_pilot_alignment_pairs

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATED_JSONL = REPO_ROOT / "data" / "annotation" / "researcher_annotated_pilot.jsonl"


class _MockFrozenBLT(nn.Module):
    """Minimal structural mock of official ByteLatentTransformer exposing ``global_transformer``."""

    def __init__(self, vocab_size: int = 260, d_global: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_global)
        self.global_transformer = nn.Linear(d_global, d_global)
        self.local_decoder = nn.Linear(d_global, vocab_size)

    def forward(self, tokens: torch.Tensor, patch_lengths: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens)  # (B, T, D)
        # Pool into M patches using patch_lengths, pass through global_transformer, broadcast back
        pls = [int(x) for x in patch_lengths[0].tolist() if int(x) > 0]
        chunks = []
        pos = 0
        for pl in pls:
            chunks.append(h[:, pos : pos + pl, :].mean(dim=1, keepdim=True))
            pos += pl
        patch_h = torch.cat(chunks, dim=1)  # (B, M, D)
        g_out = self.global_transformer(patch_h)  # hooked module!
        # Re-expand to token length deterministically
        expanded = torch.cat(
            [g_out[:, i : i + 1, :].expand(-1, pl, -1) for i, pl in enumerate(pls)],
            dim=1,
        )
        return self.local_decoder(expanded)


def _sample_vocab() -> dict[str, dict[str, list[str]]]:
    return {
        "id": {"directness": ["direct", "indirect"], "register_verified": ["formal", "casual"]},
        "en": {"directness": ["direct", "indirect"], "register_verified": ["formal", "casual"]},
    }


def _build_synthetic_patch_cache(tmp_path: Path, d_patch: int = 16) -> Path:
    """Deterministic unit-test patch-sequence cache matching the 24 pilot record IDs."""
    records = load_jsonl_records(ANNOTATED_JSONL)
    rng = np.random.default_rng(1234)
    rids: list[str] = []
    seqs: list[np.ndarray] = []
    plens: list[list[int]] = []
    nlls: list[float] = []
    ents: list[dict[str, float] | None] = []
    for r in records:
        n_bytes = len(r.text.encode("utf-8"))
        # Different patch lengths per language to test native patching summary
        step = 3 if r.language == "id" else 4
        pls = [step] * (n_bytes // step)
        if n_bytes % step:
            pls.append(n_bytes % step)
        if len(pls) < 4:
            pls = [1, 1, 1, 1]
        rids.append(r.record_id)
        seqs.append(rng.normal(size=(len(pls), d_patch)).astype(np.float32))
        plens.append(pls)
        nlls.append(1.15 if r.language == "id" else 0.95)
        ents.append({"mean": 1.2, "std": 0.3, "min": 0.4, "max": 2.1})
    return save_blt_patch_sequence_cache(
        tmp_path / "test_patch_cache.npz",
        record_ids=rids,
        patch_sequences=seqs,
        patch_lengths_list=plens,
        byte_nlls=nlls,
        entropy_stats_list=ents,
    )


# 1. Official BLT checkpoint identity & no silent substitution
def test_official_blt_checkpoint_identity_constants() -> None:
    assert OFFICIAL_BLT_REPO == "facebook/blt-1b"
    assert OFFICIAL_ENTROPY_REPO == "facebook/blt-entropy"
    assert OFFICIAL_BLT_GITHUB == "https://github.com/facebookresearch/blt"
    cfg = E3SidecarConfig()
    assert cfg.d_blt_patch == 2048
    assert cfg.lambda_kd == 0.0
    assert cfg.ema_tau == pytest.approx(0.99)


# 2. Native BLT patching diagnostics summary & round-trip cache fidelity
def test_native_blt_patching_summary_and_cache_roundtrip(tmp_path: Path) -> None:
    cache_path = _build_synthetic_patch_cache(tmp_path, d_patch=16)
    loaded = load_blt_patch_sequence_cache(cache_path)
    records = load_jsonl_records(ANNOTATED_JSONL)
    assert len(loaded["record_ids"]) == 24
    summary = summarize_native_blt_patching(
        records,
        loaded["patch_lengths"],
        loaded["byte_nlls"],
        loaded["entropy_stats"],
    )
    assert summary["id"]["n_utterances"] == 12
    assert summary["en"]["n_utterances"] == 12
    assert summary["en"]["mean_bytes_per_patch"] > summary["id"]["mean_bytes_per_patch"]
    assert summary["id"]["mean_bits_per_byte"] == pytest.approx(1.15 / math.log(2.0), abs=1e-3)
    assert sum(summary["id"]["patch_length_histogram"].values()) == summary["id"]["total_patches"]


# 3. Exact byte-generation output invariance (enable_sidecar=True vs False -> Delta BPB == 0)
def test_byte_generation_invariance_with_sidecar_enabled_vs_disabled() -> None:
    set_deterministic_seed(42)
    mock_blt = _MockFrozenBLT(vocab_size=260, d_global=16)
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=8, d_l1_specific=8, d_prop=8, d_prag=8)
    sidecar = BLTLCHBLTSidecar(cfg, _sample_vocab(), use_hierarchy=True, shared_only=False)
    wrapper = PretrainedBLTWithLCHBLTSidecar(mock_blt, sidecar, attach_module_name="global_transformer")

    # Verify frozen BLT parameters require no gradients
    assert all(not p.requires_grad for p in wrapper.blt_model.parameters())

    tokens = torch.tensor([[10, 42, 65, 97, 100, 110, 32, 99, 105, 115, 116, 101]], dtype=torch.long)
    patch_lengths = torch.tensor([[3, 3, 3, 3]], dtype=torch.long)

    out_off = wrapper(tokens, patch_lengths=patch_lengths, lang_idx=0, enable_sidecar=False)
    out_on = wrapper(tokens, patch_lengths=patch_lengths, lang_idx=0, enable_sidecar=True)

    assert torch.equal(out_off["blt_logits"], out_on["blt_logits"])
    shift_off = out_off["blt_logits"][:, :-1, :]
    shift_on = out_on["blt_logits"][:, :-1, :]
    tgt = tokens[:, 1:]
    bpb_off = F.cross_entropy(shift_off.reshape(-1, 260), tgt.reshape(-1)).item() / math.log(2.0)
    bpb_on = F.cross_entropy(shift_on.reshape(-1, 260), tgt.reshape(-1)).item() / math.log(2.0)
    assert bpb_on - bpb_off == 0.0
    assert out_on["patch_state_shape"] == [4, 16]


# 4. Language conditioning changes language-specific/pragmatic stream while keeping shared/proposition invariant
def test_language_conditioning_effect_and_shared_invariance() -> None:
    set_deterministic_seed(7)
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=8, d_l1_specific=8, d_prop=8, d_prag=8)
    sidecar = BLTLCHBLTSidecar(cfg, _sample_vocab(), use_hierarchy=True, shared_only=False)
    # Set non-zero FiLM weights to confirm conditioning pathway modulates specific/pragmatic streams
    with torch.no_grad():
        assert sidecar.online_encoder.l1_spec_film is not None
        assert sidecar.online_encoder.l2_prag_film is not None
        nn.init.normal_(sidecar.online_encoder.l1_spec_film.weight, std=0.5)
        nn.init.normal_(sidecar.online_encoder.l2_prag_film.weight, std=0.5)

    patch_seq = torch.randn(6, 16)
    out_id = sidecar.forward_patch_sequence(patch_seq, lang_idx=0)
    out_en = sidecar.forward_patch_sequence(patch_seq, lang_idx=1)

    # Shared L1 and L2 proposition streams must be strictly invariant to lang_idx for identical BLT patch input
    assert torch.allclose(out_id["z1_shared"], out_en["z1_shared"], atol=1e-6)
    assert torch.allclose(out_id["z_proposition"], out_en["z_proposition"], atol=1e-6)
    # Language-specific L1 and L2 pragmatic streams must respond to language conditioning
    assert not torch.allclose(out_id["z1_specific"], out_en["z1_specific"], atol=1e-4)
    assert not torch.allclose(out_id["z_pragmatic"], out_en["z_pragmatic"], atol=1e-4)


# 5. Shared vs language-specific representation shapes across Conditions B/C and D (SharedOnly)
def test_representation_shapes_separated_vs_shared_only() -> None:
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=10, d_l1_specific=6, d_prop=8, d_prag=12)
    sidecar_sep = BLTLCHBLTSidecar(cfg, _sample_vocab(), use_hierarchy=True, shared_only=False)
    sidecar_shared = BLTLCHBLTSidecar(
        cfg,
        {"directness": ["direct", "indirect"]},
        use_hierarchy=True,
        shared_only=True,
    )
    x = torch.randn(5, 16)
    o_sep = sidecar_sep.forward_patch_sequence(x, lang_idx=0)
    assert o_sep["z1_shared"].shape == (5, 10)
    assert o_sep["z1_specific"].shape == (5, 6)
    assert o_sep["z1_full"].shape == (5, 16)
    assert o_sep["z_proposition"].shape == (8,)
    assert o_sep["z_pragmatic"].shape == (12,)

    o_sh = sidecar_shared.forward_patch_sequence(x, lang_idx=0)
    assert o_sh["z1_shared"].shape == (5, 10)
    assert o_sh["z1_specific"].shape == (5, 0)
    assert o_sh["z_proposition"].shape == (8,)
    assert torch.equal(o_sh["z_pragmatic"], o_sh["z_proposition"])


# 6. Proposition-level multi-positive contrastive loss & masks
def test_proposition_level_multi_positive_contrastive_mask_and_loss() -> None:
    props = ["prop_a", "prop_a", "prop_b"]
    mask = _build_proposition_positive_mask(props, props, 3)
    assert mask[0, 0] and mask[0, 1] and not mask[0, 2]
    assert mask[1, 0] and mask[1, 1] and not mask[1, 2]
    assert mask[2, 2] and not mask[2, 0]

    # Aligned pairs sharing prop_a should produce lower loss than misaligned pairs
    z_id = torch.tensor([[1.0, 0.0], [0.98, 0.1], [0.0, 1.0]], requires_grad=True)
    z_en_good = torch.tensor([[0.99, 0.05], [0.97, 0.12], [0.02, 0.99]], requires_grad=True)
    z_en_bad = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    mask_t = torch.tensor(mask, dtype=torch.bool)
    loss_good = torch_multi_positive_infonce(z_id, z_en_good, mask_t, temperature=0.2)
    loss_bad = torch_multi_positive_infonce(z_id.detach(), z_en_bad, mask_t, temperature=0.2)
    assert loss_good.item() < loss_bad.item()
    loss_good.backward()
    assert z_id.grad is not None and torch.isfinite(z_id.grad).all()
    assert z_en_good.grad is not None and torch.isfinite(z_en_good.grad).all()


# 7. EMA target parameter update & strict absence of target-side gradients
def test_ema_target_update_and_zero_target_gradients() -> None:
    set_deterministic_seed(11)
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=8, d_l1_specific=8, d_prop=8, d_prag=8, ema_tau=0.9)
    sidecar = BLTLCHBLTSidecar(cfg, _sample_vocab(), use_hierarchy=True, shared_only=False)

    # Confirm all target parameters have requires_grad == False
    assert all(not p.requires_grad for p in sidecar.target_encoder.parameters())

    # Snapshot initial target & online weights
    old_tgt = [p.detach().clone() for p in sidecar.target_encoder.parameters()]

    opt = torch.optim.SGD([p for p in sidecar.parameters() if p.requires_grad], lr=0.1)
    x = torch.randn(6, 16)
    out = sidecar.forward_patch_sequence(x, lang_idx=0)
    loss = out["hier_loss"] + out["z_proposition"].pow(2).mean()
    opt.zero_grad()
    loss.backward()

    # Target encoder must receive ZERO gradients
    assert all(p.grad is None for p in sidecar.target_encoder.parameters())
    # Online encoder must receive non-zero finite gradients
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in sidecar.online_encoder.parameters())

    opt.step()
    new_onl = [p.detach().clone() for p in sidecar.online_encoder.parameters()]
    sidecar.update_ema_target(tau=0.9)

    for p_tgt, p_old, p_onl in zip(sidecar.target_encoder.parameters(), old_tgt, new_onl):
        expected = 0.9 * p_old + 0.1 * p_onl
        assert torch.allclose(p_tgt.detach(), expected, atol=1e-6)
        assert not p_tgt.requires_grad


# 8. Hierarchical prediction causality (no future patch leakage into P1 or P2 context)
def test_hierarchical_prediction_causality() -> None:
    set_deterministic_seed(99)
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=8, d_l1_specific=8, d_prop=8, d_prag=8)
    sidecar = BLTLCHBLTSidecar(cfg, _sample_vocab(), use_hierarchy=True, shared_only=False)
    sidecar.eval()

    x_base = torch.randn(8, 16)
    x_future_perturbed = x_base.clone()
    x_future_perturbed[4:] += 50.0  # Massive perturbation strictly in second half (indices 4..7)

    with torch.no_grad():
        o1 = sidecar.online_encoder(x_base, lang_idx=0)
        o2 = sidecar.online_encoder(x_future_perturbed, lang_idx=0)
        # Prefix L1 states (0..3) and P1 predictions (0..3) must be bit-for-bit identical
        assert torch.allclose(o1["z1_full"][:4], o2["z1_full"][:4], atol=1e-6)
        p1_a = sidecar.p1_predictor(o1["z1_full"][:4])
        p1_b = sidecar.p1_predictor(o2["z1_full"][:4])
        assert torch.allclose(p1_a, p1_b, atol=1e-6)
        # P2 context vector z1_full[mid - 1] (index 3) and P2 prediction must NOT leak future patches [4:]
        p2_a = sidecar.p2_predictor(o1["z1_full"][3])
        p2_b = sidecar.p2_predictor(o2["z1_full"][3])
        assert torch.allclose(p2_a, p2_b, atol=1e-6)


# 9. Zero annotation IDs or labels enter model forward pass
def test_no_annotation_ids_or_labels_enter_sidecar_forward() -> None:
    sig = inspect.signature(BLTLCHBLTSidecar.forward_patch_sequence)
    params = list(sig.parameters.keys())
    assert params == ["self", "blt_patch_seq", "lang_idx"]
    for forbidden in ("scenario_id", "pair_id", "proposition_id", "directness", "register", "social"):
        assert forbidden not in params


# 10. LOSO scenario, pair, and proposition leakage prevention on pilot dataset
def test_loso_zero_scenario_pair_proposition_leakage() -> None:
    records = load_jsonl_records(ANNOTATED_JSONL)
    human_records = [r for r in records if not r.is_provisional]
    assert len(human_records) == 24
    assert len(get_researcher_pilot_alignment_pairs(records)) == 9
    assert len(get_eligible_alignment_pairs(records)) == 0
    scenarios = sorted({r.scenario_id for r in human_records})
    assert len(scenarios) == 6
    for sc in scenarios:
        tr = [r for r in human_records if r.scenario_id != sc]
        va = [r for r in human_records if r.scenario_id == sc]
        assert {r.scenario_id for r in tr}.isdisjoint({r.scenario_id for r in va})
        assert {r.pair_id for r in tr}.isdisjoint({r.pair_id for r in va})
        assert {r.proposition_id for r in tr}.isdisjoint({r.proposition_id for r in va})


# 11. Training-only pragmatic class support filtering with explicit excluded_reasons & coverage
def test_training_only_pragmatic_support_filtering_and_metrics(tmp_path: Path) -> None:
    cache_path = _build_synthetic_patch_cache(tmp_path, d_patch=16)
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=8, d_l1_specific=8, d_prop=8, d_prag=8, epochs=2, seed=42)
    res = run_e3_blt_lc_hblt_evaluation(ANNOTATED_JSONL, cache_path, cfg=cfg, device="cpu")
    for cond_name in E3_CONDITIONS:
        cond = res["conditions"][cond_name]
        for attr, block in cond["pragmatic_preservation_oof"].items():
            assert block["n_evaluated"] + block["n_excluded_unsupported"] == block["n_total_validation"]
            for lang in ("id", "en"):
                lc = block["per_language_coverage"][lang]
                assert lc["n_evaluated"] + lc["n_excluded_unsupported"] == lc["n_total"]
            assert len(block["excluded_reasons"]) == block["n_excluded_unsupported"]
            if block["evaluable"]:
                assert 0.0 <= block["macro_f1"] <= 1.0
                assert isinstance(block["per_class_f1"], dict) and len(block["per_class_f1"]) >= 2


# 12. Determinism across all four E3 conditions under fixed seed
def test_e3_deterministic_execution_across_all_four_conditions(tmp_path: Path) -> None:
    cache_path = _build_synthetic_patch_cache(tmp_path, d_patch=16)
    cfg = E3SidecarConfig(d_blt_patch=16, d_proj_in=12, d_l1_shared=8, d_l1_specific=8, d_prop=8, d_prag=8, epochs=3, seed=42)
    r1 = run_e3_blt_lc_hblt_evaluation(ANNOTATED_JSONL, cache_path, cfg=cfg, device="cpu")
    r2 = run_e3_blt_lc_hblt_evaluation(ANNOTATED_JSONL, cache_path, cfg=cfg, device="cpu")
    for cond_name in E3_CONDITIONS:
        assert r1["conditions"][cond_name]["propositional_retrieval_oof"] == r2["conditions"][cond_name]["propositional_retrieval_oof"]
        assert r1["conditions"][cond_name]["pragmatic_preservation_oof"] == r2["conditions"][cond_name]["pragmatic_preservation_oof"]
        assert r1["conditions"][cond_name]["hierarchical_ema_diagnostics_oof"] == r2["conditions"][cond_name]["hierarchical_ema_diagnostics_oof"]
