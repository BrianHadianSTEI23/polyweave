#!/usr/bin/env python3
"""Run Experiment E3: Pretrained-BLT-Backed LC-HBLT Sidecar.

Stages:
- ``extract``: Loads official frozen Meta ``facebook/blt-1b`` and ``facebook/blt-entropy``
  (via official ``facebookresearch/blt``), verifies live exact byte-generation invariance
  (``max_abs_logit_diff == 0.0`` and ``Delta BPB == 0.0`` with sidecar enabled vs disabled),
  and caches per-patch ``global_transformer`` sequences ``(M_i, 2048)`` + native entropy
  patch lengths + per-record byte NLLs into ``blt_patch_sequences.npz`` and
  ``extraction_metadata.json``. Requires an A100-class GPU (>= 28 GiB VRAM) and approved
  Hugging Face access. Never substitutes a smaller, random, or third-party model.
- ``evaluate``: Runs all four E3 conditions (``A_BLT_Frozen``, ``B_BLT_LC``, ``C_BLT_LC_H``,
  ``D_BLT_LC_H_SharedOnly``) across identical 6-fold Leave-One-Scenario-Out (LOSO) splits
  on ``data/annotation/researcher_annotated_pilot.jsonl`` using the verified official BLT-1B
  patch-sequence cache, and writes ``experiment_results.json``.
- ``all``: Runs ``extract`` followed by ``evaluate``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from polyweave.blt_lc_hblt import (  # noqa: E402
    BLTLCHBLTSidecar,
    E3SidecarConfig,
    PretrainedBLTWithLCHBLTSidecar,
    run_e3_blt_lc_hblt_evaluation,
    save_blt_patch_sequence_cache,
)
from polyweave.blt_pilot import (  # noqa: E402
    OFFICIAL_BLT_GITHUB,
    OFFICIAL_BLT_REPO,
    OFFICIAL_ENTROPY_REPO,
)
from polyweave.dataset import load_jsonl_records  # noqa: E402
from polyweave.lc_hblt import LANG_TO_IDX  # noqa: E402


def _extract_official_blt_sequences(
    annotated_jsonl: Path,
    out_dir: Path,
    precision: str = "bf16",
    min_vram_gib: float = 28.0,
) -> dict[str, Any]:
    """Load official Meta BLT-1B + BLT-Entropy on GPU, verify Delta BPB == 0, and cache patch sequences."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "BLOCKED: Official facebook/blt-1b extraction requires a CUDA A100-class GPU "
            "(>= 28 GiB VRAM). Do not substitute a smaller or non-BLT model."
        )
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    if total_vram_gib < min_vram_gib:
        raise RuntimeError(
            f"BLOCKED: Detected GPU '{gpu_name}' has {total_vram_gib:.2f} GiB VRAM, "
            f"below the {min_vram_gib:.1f} GiB minimum required for official facebook/blt-1b "
            f"(E1 measured 26,441.55 MiB peak allocation in bf16). Run via the Colab A100 notebook."
        )

    # Import official Meta BLT implementation (must already be on sys.path / installed)
    import bytelatent.base_transformer as _bt_mod  # type: ignore[import-not-found]
    import bytelatent.model.latent_transformer as _lt_mod  # type: ignore[import-not-found]
    from bytelatent.data.patcher import to_device  # type: ignore[import-not-found]
    from bytelatent.hf import BltTokenizerAndPatcher  # type: ignore[import-not-found]
    from bytelatent.model.blt import ByteLatentTransformer  # type: ignore[import-not-found]
    from bytelatent.transformer import LMTransformer  # type: ignore[import-not-found]
    from torch.nn.attention.flex_attention import flex_attention as _torch_flex_attn

    if getattr(_lt_mod, "flex_attention_comp", None) is None or getattr(_bt_mod, "flex_attention_comp", None) is None:
        _compiled_fa = torch.compile(_torch_flex_attn, dynamic=True)
        _bt_mod.flex_attention_comp = _compiled_fa
        _lt_mod.flex_attention_comp = _compiled_fa

    dtype = torch.bfloat16 if (precision == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
    device = torch.device("cuda:0")
    records = load_jsonl_records(annotated_jsonl)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_load0 = time.perf_counter()

    entropy_model = LMTransformer.from_pretrained(OFFICIAL_ENTROPY_REPO)
    blt_model = ByteLatentTransformer.from_pretrained(OFFICIAL_BLT_REPO)
    tok_and_patcher = BltTokenizerAndPatcher.from_pretrained(OFFICIAL_BLT_REPO)

    # Keep self-attention on PyTorch SDPA while preserving official flex_attention cross-attention
    for mod in (entropy_model, blt_model):
        for m in mod.modules():
            if hasattr(m, "attn_impl"):
                m.attn_impl = "sdpa"
            if hasattr(m, "args") and hasattr(m.args, "attn_impl"):
                m.args.attn_impl = "sdpa"

    tokenizer = tok_and_patcher.tokenizer_args.build()
    patcher = tok_and_patcher.patcher_args.build()

    blt_model = blt_model.to(device=device, dtype=dtype).eval()
    for p in blt_model.parameters():
        p.requires_grad_(False)

    entropy_model = entropy_model.to(device=device, dtype=dtype).eval()
    for p in entropy_model.parameters():
        p.requires_grad_(False)

    patcher.realtime_patching = True
    patcher.entropy_model, _ = to_device(entropy_model, str(device))
    patcher_args = tok_and_patcher.patcher_args
    load_seconds = round(time.perf_counter() - t_load0, 2)

    # Live byte-generation invariance check: PretrainedBLTWithLCHBLTSidecar(enable_sidecar=True vs False)
    probe_cfg = E3SidecarConfig()
    probe_sidecar = BLTLCHBLTSidecar(
        probe_cfg,
        {"id": {"register_verified": ["a", "b"]}, "en": {"register_verified": ["a", "b"]}},
        use_hierarchy=True,
        shared_only=False,
    ).to("cpu").eval()
    live_wrapper = PretrainedBLTWithLCHBLTSidecar(
        blt_model, probe_sidecar, attach_module_name="global_transformer"
    )

    invariance_checks: list[dict[str, Any]] = []
    record_ids: list[str] = []
    patch_sequences: list[np.ndarray] = []
    patch_lengths_list: list[list[int]] = []
    byte_nlls: list[float] = []
    entropy_stats_list: list[dict[str, float] | None] = []

    t_inf0 = time.perf_counter()
    for idx, rec in enumerate(records):
        tok_ids = tokenizer.encode(rec.text, add_bos=True, add_eos=False)
        tokens = torch.tensor([tok_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            patch_lengths, patch_scores = patcher.patch(tokens, include_next_token=True)

        # Verify bit-for-bit byte-generation invariance on the first 4 records (2 ID + 2 EN)
        if idx < 4:
            out_with_sidecar = live_wrapper(
                tokens,
                patch_lengths=patch_lengths,
                lang_idx=LANG_TO_IDX[rec.language],
                enable_sidecar=True,
            )
            out_without_sidecar = live_wrapper(
                tokens,
                patch_lengths=patch_lengths,
                lang_idx=LANG_TO_IDX[rec.language],
                enable_sidecar=False,
            )
            logits_on = out_with_sidecar["blt_logits"]
            logits_off = out_without_sidecar["blt_logits"]
            max_abs_diff = float((logits_on.float() - logits_off.float()).abs().max().item())
            exact_equal = bool(torch.equal(logits_on, logits_off))
            shift_on = logits_on[:, :-1, :].float()
            shift_off = logits_off[:, :-1, :].float()
            targets = tokens[:, 1:]
            bpb_on = float(F.cross_entropy(shift_on.reshape(-1, shift_on.size(-1)), targets.reshape(-1)).item()) / math.log(2.0)
            bpb_off = float(F.cross_entropy(shift_off.reshape(-1, shift_off.size(-1)), targets.reshape(-1)).item()) / math.log(2.0)
            invariance_checks.append(
                {
                    "record_id": rec.record_id,
                    "language": rec.language,
                    "exact_logit_tensor_equal": exact_equal,
                    "max_abs_logit_diff": max_abs_diff,
                    "bpb_blt_only": round(bpb_off, 6),
                    "bpb_with_sidecar": round(bpb_on, 6),
                    "delta_bpb": round(bpb_on - bpb_off, 8),
                }
            )
            assert max_abs_diff == 0.0, f"Byte-generation invariance violated on {rec.record_id}: {max_abs_diff}"

        # Extract exact global_transformer patch sequence (M, 2048) via read-only hook
        captured: dict[str, torch.Tensor] = {}

        def _cap_hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            captured["h"] = t.detach()

        h_handle = blt_model.global_transformer.register_forward_hook(_cap_hook)
        try:
            with torch.no_grad():
                logits = blt_model(tokens, patch_lengths=patch_lengths)
        finally:
            h_handle.remove()

        patch_seq_np = captured["h"][0].float().cpu().numpy()  # (M, 2048)
        shift_logits = logits[:, :-1, :].float()
        shift_targets = tokens[:, 1:]
        nll = float(F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_targets.reshape(-1)).item())

        pl_raw = [int(v) for v in patch_lengths[0].detach().cpu().tolist() if int(v) > 0]
        ent_stats: dict[str, float] | None = None
        if patch_scores is not None:
            sc = patch_scores.float().detach().cpu().numpy().reshape(-1)
            sc = sc[np.isfinite(sc)]
            if sc.size > 0:
                ent_stats = {
                    "mean": round(float(sc.mean()), 4),
                    "std": round(float(sc.std()), 4),
                    "min": round(float(sc.min()), 4),
                    "max": round(float(sc.max()), 4),
                }

        record_ids.append(rec.record_id)
        patch_sequences.append(patch_seq_np)
        patch_lengths_list.append(pl_raw)
        byte_nlls.append(nll)
        entropy_stats_list.append(ent_stats)

    torch.cuda.synchronize(device)
    inf_seconds = round(time.perf_counter() - t_inf0, 2)
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)

    npz_path = save_blt_patch_sequence_cache(
        out_dir / "blt_patch_sequences.npz",
        record_ids=record_ids,
        patch_sequences=patch_sequences,
        patch_lengths_list=patch_lengths_list,
        byte_nlls=byte_nlls,
        entropy_stats_list=entropy_stats_list,
    )

    meta = {
        "status": "COMPLETED_OFFICIAL_BLT1B_PATCH_SEQUENCE_EXTRACTION",
        "official_blt_repo": OFFICIAL_BLT_REPO,
        "official_entropy_repo": OFFICIAL_ENTROPY_REPO,
        "official_blt_github": OFFICIAL_BLT_GITHUB,
        "model_substituted": False,
        "attachment_module": "blt_model.global_transformer",
        "patch_hidden_dim": int(patch_sequences[0].shape[-1]),
        "n_records_extracted": len(record_ids),
        "gpu_name": gpu_name,
        "gpu_total_vram_gib": round(total_vram_gib, 2),
        "precision": precision,
        "load_seconds": load_seconds,
        "inference_seconds": inf_seconds,
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_res_mib,
        "native_patcher_config": {
            "patching_mode": str(getattr(patcher_args, "patching_mode", "entropy")),
            "threshold": getattr(patcher_args, "threshold", None),
            "threshold_add": getattr(patcher_args, "threshold_add", None),
            "max_patch_length": getattr(patcher_args, "max_patch_length", None),
            "realtime_patching": True,
        },
        "live_byte_generation_invariance_checks": invariance_checks,
        "max_abs_logit_diff_across_checked_records": max(
            c["max_abs_logit_diff"] for c in invariance_checks
        ),
        "max_abs_delta_bpb_across_checked_records": max(
            abs(c["delta_bpb"]) for c in invariance_checks
        ),
        "patch_cache_path": str(npz_path),
    }
    meta_path = out_dir / "extraction_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    del live_wrapper, blt_model, entropy_model
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PolyWeave Experiment E3 (Pretrained-BLT-Backed LC-HBLT).")
    parser.add_argument("--stage", choices=("extract", "evaluate", "all"), required=True)
    parser.add_argument(
        "--annotated-jsonl",
        type=Path,
        default=REPO_ROOT / "data" / "annotation" / "researcher_annotated_pilot.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "experiments" / "blt_lc_hblt",
    )
    parser.add_argument(
        "--patch-cache",
        type=Path,
        default=None,
        help="Path to official BLT-1B blt_patch_sequences.npz (defaults to <out-dir>/blt_patch_sequences.npz).",
    )
    parser.add_argument(
        "--extraction-metadata",
        type=Path,
        default=None,
        help="Path to extraction_metadata.json (defaults to <out-dir>/extraction_metadata.json if present).",
    )
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_cache = args.patch_cache or (out_dir / "blt_patch_sequences.npz")
    meta_path = args.extraction_metadata or (out_dir / "extraction_metadata.json")

    extraction_meta: dict[str, Any] | None = None
    if args.stage in ("extract", "all"):
        extraction_meta = _extract_official_blt_sequences(
            annotated_jsonl=args.annotated_jsonl,
            out_dir=out_dir,
            precision=args.precision,
        )
        print(json.dumps({"stage": "extract", "status": extraction_meta["status"]}, indent=2))

    if args.stage in ("evaluate", "all"):
        if not patch_cache.exists():
            raise FileNotFoundError(
                f"Official BLT-1B patch-sequence cache not found at {patch_cache}. "
                "Run --stage extract on an authorized A100 GPU (or via notebooks/polyweave_e3_blt_lc_hblt_colab_a100.ipynb) first."
            )
        if extraction_meta is None and meta_path.exists():
            extraction_meta = json.loads(meta_path.read_text(encoding="utf-8"))

        cfg = E3SidecarConfig(epochs=args.epochs, seed=args.seed)
        results = run_e3_blt_lc_hblt_evaluation(
            annotated_jsonl_path=args.annotated_jsonl,
            patch_cache_npz_path=patch_cache,
            cfg=cfg,
            device=args.device,
            extraction_metadata=extraction_meta,
        )
        res_path = out_dir / "experiment_results.json"
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "stage": "evaluate",
                    "status": results["status"],
                    "output_file": str(res_path),
                    "conditions": {
                        k: {
                            "mrr": v["propositional_retrieval_oof"]["mrr"],
                            "r1": v["propositional_retrieval_oof"]["recall_at_1"],
                            "dir_f1": v["pragmatic_preservation_oof"]["directness"].get("macro_f1"),
                            "reg_f1": v["pragmatic_preservation_oof"]["register_verified"].get("macro_f1"),
                        }
                        for k, v in results["conditions"].items()
                    },
                },
                indent=2,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
