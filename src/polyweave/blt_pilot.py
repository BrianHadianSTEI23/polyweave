"""Stage A (frozen official BLT-1B preflight & extraction) and Stage C (E1 C0/C1/C2 pilot).

CRITICAL SCIENTIFIC BOUNDARIES:
- Stage A targets ONLY the official Meta BLT-1B (`facebook/blt-1b`) and
  `facebook/blt-entropy` checkpoints via `facebookresearch/blt` (`bytelatent`).
  It NEVER substitutes another model or fabricates inference results.
- Stage C trains ONLY lightweight downstream linear projections and heads over
  frozen extracted representations, strictly using Leave-One-Scenario-Out (LOSO)
  grouped validation and refusing synthetic provisional labels as ground truth.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .dataset import load_jsonl_records
from .schema import PolyWeaveRecord
from .utf8_alignment import byte_length
from .validation import get_eligible_alignment_pairs, get_researcher_pilot_alignment_pairs

OFFICIAL_BLT_REPO = "facebook/blt-1b"
OFFICIAL_ENTROPY_REPO = "facebook/blt-entropy"
OFFICIAL_BLT_GITHUB = "https://github.com/facebookresearch/blt"


def _run_cmd(cmd: list[str], timeout: int = 10) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return out.strip()
    except Exception:
        return None


def _http_status(url: str, timeout: int = 8) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:
        return None


def _hf_model_metadata(repo_id: str, timeout: int = 8) -> dict[str, Any]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        siblings = data.get("siblings", [])
        total_bytes = sum(int(s.get("size", 0) or 0) for s in siblings)
        return {
            "reachable": True,
            "repo_id": repo_id,
            "gated": data.get("gated"),
            "total_bytes": total_bytes,
            "total_gb": round(total_bytes / 1e9, 3),
            "files": [
                {"rfilename": s.get("rfilename"), "size_mb": round((s.get("size", 0) or 0) / 1e6, 2)}
                for s in siblings
            ],
        }
    except Exception as exc:
        return {"reachable": False, "repo_id": repo_id, "error": str(exc)}


def run_hardware_and_blt_preflight(check_remote_hf: bool = True) -> dict[str, Any]:
    """Inspect real host hardware, disk/RAM/VRAM headroom, HF auth, and official BLT availability."""
    gpu_info: dict[str, Any] = {"available": False}
    smi_csv = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if smi_csv:
        parts = [p.strip() for p in smi_csv.splitlines()[0].split(",")]
        if len(parts) >= 5:
            gpu_info = {
                "available": True,
                "name": parts[0],
                "vram_total_mib": int(parts[1]),
                "vram_used_mib": int(parts[2]),
                "vram_free_mib": int(parts[3]),
                "driver_version": parts[4],
            }
    smi_full = _run_cmd(["nvidia-smi"])
    if smi_full and "CUDA Version:" in smi_full:
        try:
            cuda_driver_ver = smi_full.split("CUDA Version:")[1].strip().split()[0]
            gpu_info["cuda_driver_version"] = cuda_driver_ver
        except Exception:
            pass

    # CPU & RAM
    cpu_model = platform.processor() or "unknown"
    lscpu_out = _run_cmd(["lscpu"])
    if lscpu_out:
        for line in lscpu_out.splitlines():
            if line.startswith("Model name:"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    mem_info: dict[str, Any] = {}
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        raw_mem = {}
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                toks = v.strip().split()
                if toks and toks[0].isdigit():
                    raw_mem[k] = int(toks[0])  # KiB
        mem_info = {
            "ram_total_gib": round(raw_mem.get("MemTotal", 0) / (1024 * 1024), 2),
            "ram_available_gib": round(raw_mem.get("MemAvailable", 0) / (1024 * 1024), 2),
            "swap_total_gib": round(raw_mem.get("SwapTotal", 0) / (1024 * 1024), 2),
            "swap_free_gib": round(raw_mem.get("SwapFree", 0) / (1024 * 1024), 2),
        }

    disk_usage = shutil.disk_usage(Path.home())
    disk_info = {
        "mount_checked": str(Path.home()),
        "total_gib": round(disk_usage.total / (1024**3), 2),
        "used_gib": round(disk_usage.used / (1024**3), 2),
        "free_gib": round(disk_usage.free / (1024**3), 2),
    }

    # Torch & official bytelatent check (in current interpreter)
    torch_info: dict[str, Any] = {"installed": importlib.util.find_spec("torch") is not None}
    if torch_info["installed"]:
        import torch  # type: ignore

        torch_info["version"] = torch.__version__
        torch_info["cuda_available"] = bool(torch.cuda.is_available())
        torch_info["cuda_runtime_version"] = torch.version.cuda
        if torch.cuda.is_available():
            torch_info["device_name"] = torch.cuda.get_device_name(0)

    bytelatent_installed = importlib.util.find_spec("bytelatent") is not None
    xformers_installed = importlib.util.find_spec("xformers") is not None

    # Check HF token presence WITHOUT ever reading or exposing the token value
    hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    hf_auth_present = bool(
        hf_token_file.exists()
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    blt_cached = (hf_hub_cache / "models--facebook--blt-1b").exists()
    entropy_cached = (hf_hub_cache / "models--facebook--blt-entropy").exists()

    remote_meta: dict[str, Any] = {}
    if check_remote_hf:
        remote_meta["blt_1b"] = _hf_model_metadata(OFFICIAL_BLT_REPO)
        remote_meta["blt_entropy"] = _hf_model_metadata(OFFICIAL_ENTROPY_REPO)
        remote_meta["blt_1b_config_http_unauthenticated"] = _http_status(
            f"https://huggingface.co/{OFFICIAL_BLT_REPO}/resolve/main/config.json"
        )

    blockers: list[dict[str, str]] = []
    if not blt_cached and not hf_auth_present:
        blockers.append(
            {
                "code": "BLOCKED_HF_GATED_ACCESS_MISSING_AUTH",
                "detail": (
                    f"{OFFICIAL_BLT_REPO} and {OFFICIAL_ENTROPY_REPO} require manual Hugging Face "
                    "access approval (HTTP 401 without token); no local cache or HF token detected."
                ),
            }
        )
    elif not blt_cached and hf_auth_present and check_remote_hf:
        try:
            from huggingface_hub import get_hf_file_metadata, hf_hub_url  # type: ignore

            get_hf_file_metadata(hf_hub_url(OFFICIAL_BLT_REPO, "config.json"))
            get_hf_file_metadata(hf_hub_url(OFFICIAL_ENTROPY_REPO, "config.json"))
        except Exception as exc:
            blockers.append(
                {
                    "code": "BLOCKED_HF_GATED_ACCESS_NOT_APPROVED",
                    "detail": (
                        f"Hugging Face auth token is present, but gated access to {OFFICIAL_BLT_REPO} "
                        f"or {OFFICIAL_ENTROPY_REPO} failed ({type(exc).__name__}). Request/await manual "
                        "approval on the Hugging Face model pages."
                    ),
                }
            )
    if not bytelatent_installed:
        blockers.append(
            {
                "code": "BLOCKED_BYTELATENT_NOT_INSTALLED",
                "detail": (
                    f"Official {OFFICIAL_BLT_GITHUB} (`bytelatent`) package is not installed in "
                    "this Python environment (requires pinned xformers build)."
                ),
            }
        )
    needed_gb = 9.67
    if remote_meta.get("blt_1b", {}).get("total_gb") and remote_meta.get("blt_entropy", {}).get("total_gb"):
        needed_gb = round(
            remote_meta["blt_1b"]["total_gb"] + remote_meta["blt_entropy"]["total_gb"], 2
        )
    if not blt_cached and disk_info["free_gib"] < needed_gb + 1.5:
        blockers.append(
            {
                "code": "BLOCKED_INSUFFICIENT_DISK_SPACE",
                "detail": (
                    f"Only {disk_info['free_gib']} GiB free disk on {disk_info['mount_checked']}, "
                    f"while official {OFFICIAL_BLT_REPO} + {OFFICIAL_ENTROPY_REPO} require ~{needed_gb} GB "
                    "for weights alone before virtual environment dependencies."
                ),
            }
        )
    if gpu_info.get("available") and gpu_info.get("vram_free_mib", 0) < 4096:
        blockers.append(
            {
                "code": "WARNING_VRAM_BELOW_BLT1B_CHECKPOINT_SIZE",
                "detail": (
                    f"RTX 3050 has {gpu_info.get('vram_free_mib')} MiB free / "
                    f"{gpu_info.get('vram_total_mib')} MiB total VRAM, whereas {OFFICIAL_BLT_REPO} "
                    "model.safetensors is ~9.07 GB (dominated by hash n-gram tables + 1B weights); "
                    "full GPU placement is infeasible without CPU-offloaded hash embeddings."
                ),
            }
        )
    if mem_info.get("ram_total_gib", 999) < 12.0:
        blockers.append(
            {
                "code": "WARNING_LOW_SYSTEM_RAM_FOR_CPU_OFFLOAD",
                "detail": (
                    f"Host has {mem_info.get('ram_total_gib')} GiB total RAM "
                    f"({mem_info.get('ram_available_gib')} GiB available; "
                    f"{mem_info.get('swap_free_gib')} GiB free swap), creating severe OOM/swap-thrash "
                    "risk when loading a 9.07 GB checkpoint onto CPU."
                ),
            }
        )

    hard_blocker_codes = [b["code"] for b in blockers if b["code"].startswith("BLOCKED_")]

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "official_checkpoints": {
            "blt_repo": OFFICIAL_BLT_REPO,
            "entropy_repo": OFFICIAL_ENTROPY_REPO,
            "implementation_repo": OFFICIAL_BLT_GITHUB,
        },
        "hardware": {
            "cpu_model": cpu_model,
            "cpu_logical_cores": os.cpu_count(),
            "gpu": gpu_info,
            "memory": mem_info,
            "disk": disk_info,
        },
        "software": {
            "python_version": platform.python_version(),
            "torch": torch_info,
            "bytelatent_installed": bytelatent_installed,
            "xformers_installed": xformers_installed,
            "hf_auth_present": hf_auth_present,
            "blt_1b_locally_cached": blt_cached,
            "blt_entropy_locally_cached": entropy_cached,
        },
        "remote_hf_metadata": remote_meta,
        "ready_for_real_blt1b_inference": len(hard_blocker_codes) == 0,
        "hard_blockers": hard_blocker_codes,
        "diagnostics": blockers,
    }


def extract_blt1b_representations(
    dataset_jsonl_path: str | Path,
    benchmark_out_path: str | Path,
    features_out_path: str | Path,
    device: str = "auto",
    dtype: str = "bf16",
    local_blt_dir: str | None = None,
    local_entropy_dir: str | None = None,
) -> dict[str, Any]:
    """Stage A: Attempt frozen official Meta BLT-1B inference & representation extraction.

    Primary representation: mean-pooled Global Latent Transformer patch output
    (maps directly to global cross-patch communicative scope in PolyWeave).
    Secondary diagnostic: mean-pooled Local Encoder byte representation (when hookable).
    """
    records = load_jsonl_records(dataset_jsonl_path)
    preflight = run_hardware_and_blt_preflight(check_remote_hf=(local_blt_dir is None))

    out_bench = Path(benchmark_out_path)
    out_bench.parent.mkdir(parents=True, exist_ok=True)

    # Check if official local paths override remote HF auth blocker
    using_local = bool(local_blt_dir and local_entropy_dir)
    provisional_n = sum(1 for r in records if r.is_provisional)
    human_single_n = sum(1 for r in records if r.native_review_status == "human_reviewed_single")
    if provisional_n > 0:
        prov_msg = (
            f"Input dataset contains {provisional_n}/{len(records)} provisional records; "
            "baseline inference metrics are preliminary diagnostics, not human ground truth."
        )
    elif human_single_n > 0:
        prov_msg = (
            f"Input dataset contains {human_single_n}/{len(records)} single-researcher pilot records "
            "(native_review_status='human_reviewed_single'), NOT independently adjudicated ground truth."
        )
    else:
        prov_msg = "All records are independently_adjudicated."

    if not using_local and not preflight["ready_for_real_blt1b_inference"]:
        result = {
            "status": "BLOCKED_CANNOT_LOAD_OFFICIAL_BLT1B",
            "inference_executed": False,
            "representations_extracted": False,
            "dataset_path": str(dataset_jsonl_path),
            "record_count": len(records),
            "dataset_provenance_warning": prov_msg,
            "official_model_requested": OFFICIAL_BLT_REPO,
            "official_entropy_model_requested": OFFICIAL_ENTROPY_REPO,
            "model_substituted": False,
            "preflight": preflight,
            "per_record_results": [],
        }
        out_bench.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return result

    # Real official bytelatent loading path (executed only when official package + weights exist)
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from bytelatent.data.patcher import to_device  # type: ignore
        from bytelatent.hf import BltTokenizerAndPatcher  # type: ignore
        from bytelatent.model.blt import ByteLatentTransformer  # type: ignore
        from bytelatent.transformer import LMTransformer  # type: ignore
    except Exception as exc:
        result = {
            "status": "BLOCKED_BYTELATENT_IMPORT_ERROR",
            "inference_executed": False,
            "representations_extracted": False,
            "error": str(exc),
            "preflight": preflight,
            "per_record_results": [],
        }
        out_bench.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return result

    use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
    target_device = torch.device("cuda" if use_cuda else "cpu")
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = dtype_map.get(dtype, torch.bfloat16 if use_cuda else torch.float32)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_load_start = time.perf_counter()
    try:
        if using_local:
            entropy_model = LMTransformer.from_pretrained(local_entropy_dir, local_files_only=True)
            blt_model = ByteLatentTransformer.from_pretrained(local_blt_dir, local_files_only=True)
            tok_and_patcher = BltTokenizerAndPatcher.from_pretrained(local_blt_dir, local_files_only=True)
        else:
            entropy_model = LMTransformer.from_pretrained(OFFICIAL_ENTROPY_REPO)
            blt_model = ByteLatentTransformer.from_pretrained(OFFICIAL_BLT_REPO)
            tok_and_patcher = BltTokenizerAndPatcher.from_pretrained(OFFICIAL_BLT_REPO)

        tokenizer = tok_and_patcher.tokenizer_args.build()
        patcher = tok_and_patcher.patcher_args.build()
        blt_model = blt_model.to(device=target_device, dtype=torch_dtype).eval()
        for p in blt_model.parameters():
            p.requires_grad_(False)
        patcher.realtime_patching = True
        patcher.entropy_model, _ = to_device(entropy_model.eval(), str(target_device))
    except Exception as exc:
        result = {
            "status": "BLOCKED_MODEL_LOAD_FAILED",
            "inference_executed": False,
            "representations_extracted": False,
            "device_attempted": str(target_device),
            "dtype_attempted": str(torch_dtype),
            "error": str(exc),
            "peak_vram_allocated_mib": (
                round(torch.cuda.max_memory_allocated() / (1024**2), 2) if use_cuda else 0.0
            ),
            "peak_vram_reserved_mib": (
                round(torch.cuda.max_memory_reserved() / (1024**2), 2) if use_cuda else 0.0
            ),
            "preflight": preflight,
            "per_record_results": [],
        }
        out_bench.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return result

    load_seconds = round(time.perf_counter() - t_load_start, 3)

    # Register forward hooks on primary (global_transformer) and secondary (local_encoder) modules.
    # Note: in official bytelatent/model/blt.py:
    # - local_encoder(...) returns ((h_encoder, h_cross), cache_encoder)
    # - global_transformer(...) returns (h, cache)
    captured: dict[str, Any] = {}

    def _extract_first_tensor(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, (tuple, list)) and len(obj) > 0:
            return _extract_first_tensor(obj[0])
        return None

    def _make_hook(name: str):
        def _hook(_mod, _inp, output):
            tensor = _extract_first_tensor(output)
            if isinstance(tensor, torch.Tensor):
                captured[name] = tensor.detach().float().cpu()
        return _hook

    hooks = []
    if hasattr(blt_model, "global_transformer"):
        hooks.append(blt_model.global_transformer.register_forward_hook(_make_hook("global_transformer")))
    if hasattr(blt_model, "local_encoder"):
        hooks.append(blt_model.local_encoder.register_forward_hook(_make_hook("local_encoder")))

    per_record: list[dict[str, Any]] = []
    global_vecs: list[Any] = []
    local_vecs: list[Any] = []
    record_ids: list[str] = []

    try:
        with torch.inference_mode():
            for rec in records:
                captured.clear()
                t0 = time.perf_counter()
                tok_ids = tokenizer.encode(rec.text, add_bos=True, add_eos=False)
                tokens = torch.tensor([tok_ids], dtype=torch.long, device=target_device)
                # Official bytelatent/generate_blt.py passes include_next_token=True so
                # decoder_patch_ids_from_lengths invariants hold.
                patch_lengths, patch_scores = patcher.patch(tokens, include_next_token=True)
                logits = blt_model(tokens, patch_lengths=patch_lengths)
                if use_cuda:
                    torch.cuda.synchronize()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                # Byte-level next-token negative log-likelihood
                nll = None
                if isinstance(logits, torch.Tensor) and logits.ndim == 3 and tokens.shape[1] > 1:
                    shift_logits = logits[:, :-1, :].float()
                    shift_targets = tokens[:, 1:]
                    nll = round(
                        float(F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_targets.reshape(-1)).item()),
                        4,
                    )

                pl_list = [int(x) for x in patch_lengths[0].tolist() if int(x) > 0]
                entropy_stats = None
                if isinstance(patch_scores, torch.Tensor):
                    sc = patch_scores[0].float().cpu().tolist()
                    if sc:
                        entropy_stats = {
                            "mean": round(sum(sc) / len(sc), 4),
                            "max": round(max(sc), 4),
                            "min": round(min(sc), 4),
                        }

                g_tensor = captured.get("global_transformer")
                l_tensor = captured.get("local_encoder")
                if g_tensor is None:
                    raise RuntimeError("Hook on blt_model.global_transformer did not capture output")

                g_pooled = g_tensor[0].mean(dim=0).numpy()
                global_vecs.append(g_pooled)
                if l_tensor is not None:
                    local_vecs.append(l_tensor[0].mean(dim=0).numpy())
                record_ids.append(rec.record_id)

                per_record.append(
                    {
                        "record_id": rec.record_id,
                        "pair_id": rec.pair_id,
                        "scenario_id": rec.scenario_id,
                        "language": rec.language,
                        "utf8_bytes": byte_length(rec.text),
                        "success": True,
                        "latency_ms": latency_ms,
                        "byte_nll": nll,
                        "patch_count": len(pl_list),
                        "patch_length_mean": round(sum(pl_list) / len(pl_list), 3) if pl_list else None,
                        "patch_length_max": max(pl_list) if pl_list else None,
                        "entropy_stats": entropy_stats,
                        "primary_component": "global_transformer",
                        "primary_dim": int(g_pooled.shape[-1]),
                        "secondary_component": "local_encoder" if l_tensor is not None else None,
                    }
                )
    finally:
        for h in hooks:
            h.remove()

    out_feat = Path(features_out_path)
    out_feat.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {
        "record_ids": np.array(record_ids),
        "global_representations": np.stack(global_vecs, axis=0).astype("float32"),
    }
    if len(local_vecs) == len(record_ids):
        save_kwargs["local_representations"] = np.stack(local_vecs, axis=0).astype("float32")
    np.savez(out_feat, **save_kwargs)

    result = {
        "status": "COMPLETED_FROZEN_BLT1B_INFERENCE",
        "inference_executed": True,
        "representations_extracted": True,
        "official_model_used": local_blt_dir or OFFICIAL_BLT_REPO,
        "official_entropy_model_used": local_entropy_dir or OFFICIAL_ENTROPY_REPO,
        "device": str(target_device),
        "dtype": str(torch_dtype),
        "batch_size": 1,
        "backbone_frozen": True,
        "model_load_seconds": load_seconds,
        "peak_vram_allocated_mib": (
            round(torch.cuda.max_memory_allocated() / (1024**2), 2) if use_cuda else 0.0
        ),
        "peak_vram_reserved_mib": (
            round(torch.cuda.max_memory_reserved() / (1024**2), 2) if use_cuda else 0.0
        ),
        "primary_representation": {
            "component": "global_transformer",
            "pooling": "mean_over_patches",
            "rationale": "Global patch representations aggregate cross-patch context corresponding to LC-HBLT Level-2 communicative scope.",
        },
        "features_path": str(out_feat),
        "record_count": len(per_record),
        "preflight": preflight,
        "per_record_results": per_record,
    }
    out_bench.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Stage C: E1 Frozen BLT-1B Representational Separation Pilot (C0 / C1 / C2)
# ---------------------------------------------------------------------------


def _l2_normalize_with_norms(arr: Any, eps: float = 1e-8) -> tuple[Any, Any]:
    import numpy as np  # type: ignore

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    denom = np.maximum(norms, eps)
    return arr / denom, denom


def _l2_normalize(arr: Any, eps: float = 1e-8) -> Any:
    z, _ = _l2_normalize_with_norms(arr, eps=eps)
    return z


def _l2_norm_backward(grad_z: Any, z: Any, denom: Any) -> Any:
    """Exact Jacobian-vector product dL/du for z = u / max(||u||_2, eps)."""
    import numpy as np  # type: ignore

    dot = np.sum(z * grad_z, axis=-1, keepdims=True)
    return (grad_z - z * dot) / denom


def _build_proposition_positive_mask(
    prop_ids_id: list[str] | None,
    prop_ids_en: list[str] | None,
    n: int,
) -> Any:
    """Build boolean positive mask M[i, j] = (prop_ids_id[i] == prop_ids_en[j])."""
    import numpy as np  # type: ignore

    if prop_ids_id is None and prop_ids_en is None:
        return np.eye(n, dtype=bool)
    if prop_ids_id is None or prop_ids_en is None:
        raise ValueError("Provide both prop_ids_id and prop_ids_en, or neither.")
    if len(prop_ids_id) != n or len(prop_ids_en) != n:
        raise ValueError(f"Expected {n} proposition IDs, got id={len(prop_ids_id)}, en={len(prop_ids_en)}.")
    mask = np.array([[pid_i == pid_j for pid_j in prop_ids_en] for pid_i in prop_ids_id], dtype=bool)
    if not np.all(mask.any(axis=1)) or not np.all(mask.any(axis=0)):
        raise ValueError("Every row and column of the multi-positive mask must have at least one positive.")
    return mask


def _masked_row_logsumexp_and_softmax(logits: Any, mask: Any) -> tuple[Any, Any]:
    """Numerically stable logsumexp and softmax restricted to True entries per row."""
    import numpy as np  # type: ignore

    masked = np.where(mask, logits, -np.inf)
    row_max = np.max(masked, axis=1, keepdims=True)
    exp_pos = np.where(mask, np.exp(logits - row_max), 0.0)
    sum_pos = exp_pos.sum(axis=1, keepdims=True)
    lse = row_max + np.log(sum_pos)
    probs = exp_pos / sum_pos
    return lse, probs


def _symmetric_infonce_loss_and_grad(
    x_id: Any,
    x_en: Any,
    w: Any,
    l2_reg: float = 1e-2,
    temperature: float = 0.2,
    eps: float = 1e-8,
    pos_mask: Any | None = None,
) -> tuple[float, Any]:
    """Compute symmetric multi-positive InfoNCE + 0.5 * l2_reg * ||W||_F^2 and exact dL/dW.

    When ``pos_mask`` is provided (boolean N x N matrix where True marks pairs sharing
    a canonical ``proposition_id``), the numerator sums exp(s_ij / T) across the entire
    positive set P(i) and distributes probability across all positives in the gradient.
    Includes the exact L2-normalization Jacobian for both Indonesian and English paths:
    dL/du = (g - z * (z^T g)) / max(||u||_2, eps).
    """
    import numpy as np  # type: ignore

    n = x_id.shape[0]
    mask = np.eye(n, dtype=bool) if pos_mask is None else np.asarray(pos_mask, dtype=bool)
    if mask.shape != (n, n):
        raise ValueError(f"pos_mask must have shape {(n, n)}, got {mask.shape}")
    if not np.all(mask.any(axis=1)) or not np.all(mask.any(axis=0)):
        raise ValueError("Every row and column of pos_mask must contain at least one positive.")

    u_id = x_id @ w
    u_en = x_en @ w
    z_id, denom_id = _l2_normalize_with_norms(u_id, eps=eps)
    z_en, denom_en = _l2_normalize_with_norms(u_en, eps=eps)

    logits = (z_id @ z_en.T) / temperature
    all_mask = np.ones((n, n), dtype=bool)

    # Direction i -> e
    lse_all_i2e, p_i2e = _masked_row_logsumexp_and_softmax(logits, all_mask)
    lse_pos_i2e, q_i2e = _masked_row_logsumexp_and_softmax(logits, mask)
    loss_i2e = -float(np.mean(lse_pos_i2e - lse_all_i2e))

    # Direction e -> i
    logits_t = logits.T
    mask_t = mask.T
    lse_all_e2i, p_e2i = _masked_row_logsumexp_and_softmax(logits_t, all_mask)
    lse_pos_e2i, q_e2i = _masked_row_logsumexp_and_softmax(logits_t, mask_t)
    loss_e2i = -float(np.mean(lse_pos_e2i - lse_all_e2i))

    reg_loss = 0.5 * l2_reg * float(np.sum(w * w))
    total_loss = 0.5 * (loss_i2e + loss_e2i) + reg_loss

    d_logits = 0.5 * ((p_i2e - q_i2e) + (p_e2i - q_e2i).T) / (n * temperature)
    grad_z_id = d_logits @ z_en
    grad_z_en = d_logits.T @ z_id

    grad_u_id = _l2_norm_backward(grad_z_id, z_id, denom_id)
    grad_u_en = _l2_norm_backward(grad_z_en, z_en, denom_en)
    grad_w = (x_id.T @ grad_u_id) + (x_en.T @ grad_u_en) + l2_reg * w
    return total_loss, grad_w


def _fit_linear_alignment_projection(
    x_id: Any,
    x_en: Any,
    proj_dim: int,
    seed: int,
    steps: int = 120,
    lr: float = 0.05,
    l2_reg: float = 1e-2,
    temperature: float = 0.2,
    pos_mask: Any | None = None,
) -> Any:
    """Fit a lightweight shared linear projection W (d -> proj_dim) via symmetric multi-positive InfoNCE."""
    import numpy as np  # type: ignore

    rng = np.random.default_rng(seed)
    d_in = x_id.shape[1]
    w = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, proj_dim)).astype(np.float64)
    n = x_id.shape[0]
    if n < 2:
        return w

    for _ in range(steps):
        _, grad_w = _symmetric_infonce_loss_and_grad(
            x_id=x_id,
            x_en=x_en,
            w=w,
            l2_reg=l2_reg,
            temperature=temperature,
            pos_mask=pos_mask,
        )
        w -= lr * grad_w
    return w


def _fit_ridge_classifier(
    x_train: Any,
    y_train: list[str],
    classes: list[str],
    l2_reg: float = 1.0,
) -> tuple[Any, Any]:
    """Closed-form L2-regularized multi-class linear head (fast, deterministic, CPU-only)."""
    import numpy as np  # type: ignore

    n, d = x_train.shape
    x_aug = np.concatenate([x_train, np.ones((n, 1), dtype=np.float64)], axis=1)
    y_mat = np.zeros((n, len(classes)), dtype=np.float64)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    for i, lbl in enumerate(y_train):
        y_mat[i, cls_to_idx[lbl]] = 1.0

    reg = l2_reg * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0  # do not regularize bias
    w_aug = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_mat)
    return w_aug[:-1, :], w_aug[-1, :]


def _predict_ridge_classifier(x: Any, w: Any, b: Any, classes: list[str]) -> list[str]:
    import numpy as np  # type: ignore

    scores = x @ w + b
    idxs = np.argmax(scores, axis=1)
    return [classes[int(i)] for i in idxs]


def _evaluate_fold_retrieval_queries(
    x_query_id: Any,
    query_pair_ids: list[str],
    query_prop_ids: list[str],
    x_cand_en: Any,
    cand_pair_ids: list[str],
    cand_prop_ids: list[str],
    w_proj: Any,
) -> list[dict[str, Any]]:
    """Rank held-out Indonesian queries against the full fixed English candidate bank
    using a SINGLE fold-specific projection matrix ``w_proj`` and canonical
    ``proposition_id`` multi-positive relevance.

    Critical invariants:
    1. Both the query and every English candidate are projected with ``w_proj``
       before computing cosine similarities (no cross-fold projection mixing).
    2. An English candidate is relevant iff ``cand_prop_id == query_prop_id``.
       Distinct pairs sharing a ``proposition_id`` are all positives and are
       NEVER counted as negatives.
    3. Multi-positive rank is the 1-indexed rank of the FIRST relevant candidate.
    """
    import numpy as np  # type: ignore

    if len(query_pair_ids) != len(query_prop_ids):
        raise ValueError("query_pair_ids and query_prop_ids must have identical lengths.")
    if len(cand_pair_ids) != len(cand_prop_ids):
        raise ValueError("cand_pair_ids and cand_prop_ids must have identical lengths.")

    z_q = _l2_normalize(x_query_id @ w_proj)
    z_cand = _l2_normalize(x_cand_en @ w_proj)
    sim = z_q @ z_cand.T  # shape: (n_queries, n_candidates)
    n_cand = len(cand_pair_ids)

    query_results: list[dict[str, Any]] = []
    for i, (pid, q_prop) in enumerate(zip(query_pair_ids, query_prop_ids)):
        pos_indices = [j for j, cp in enumerate(cand_prop_ids) if cp == q_prop]
        if not pos_indices:
            raise ValueError(
                f"Query pair_id '{pid}' (proposition_id='{q_prop}') has no relevant candidate in English bank."
            )
        neg_indices = [j for j, cp in enumerate(cand_prop_ids) if cp != q_prop]
        row = sim[i]
        pos_sims = [float(row[j]) for j in pos_indices]
        neg_sims = [float(row[j]) for j in neg_indices]
        best_pos_sim = max(pos_sims)
        # 1-indexed rank of the FIRST relevant candidate (candidates strictly > best_pos_sim + 1)
        first_relevant_rank = 1 + int(np.sum(row > best_pos_sim))
        query_results.append(
            {
                "pair_id": pid,
                "proposition_id": q_prop,
                "rank": first_relevant_rank,
                "n_relevant_candidates": len(pos_indices),
                "pos_cosines": pos_sims,
                "neg_cosines": neg_sims,
                "n_candidates": n_cand,
            }
        )
    return query_results


def _aggregate_fold_retrieval_results(
    query_results: list[dict[str, Any]],
    candidate_bank_size: int,
) -> dict[str, Any]:
    """Aggregate proposition-level multi-positive per-query ranks and cosine similarities across LOSO folds."""
    n_queries = len(query_results)
    if n_queries < 1 or candidate_bank_size < 2:
        return {
            "evaluable": False,
            "reason": (
                f"Need >= 1 query and >= 2 candidates for retrieval, got "
                f"queries={n_queries}, candidates={candidate_bank_size}"
            ),
            "n_pairs": n_queries,
            "candidate_bank_size": candidate_bank_size,
        }

    ranks = [int(q["rank"]) for q in query_results]
    pos_sims = [float(s) for q in query_results for s in q["pos_cosines"]]
    neg_sims = [float(s) for q in query_results for s in q["neg_cosines"]]

    r1 = sum(1 for r in ranks if r <= 1) / n_queries
    r5: float | str = (
        (sum(1 for r in ranks if r <= 5) / n_queries) if candidate_bank_size >= 5 else "not_evaluable"
    )
    mrr = sum(1.0 / r for r in ranks) / n_queries
    return {
        "evaluable": True,
        "n_pairs": n_queries,
        "candidate_bank_size": candidate_bank_size,
        "relevance_criterion": "proposition_id_multi_positive",
        "projection_protocol": "single_fold_projection_applied_to_query_and_full_candidate_bank",
        "recall_at_1": round(r1, 4),
        "recall_at_5": round(r5, 4) if isinstance(r5, float) else r5,
        "mrr": round(mrr, 4),
        "mean_pos_cosine": round(sum(pos_sims) / len(pos_sims), 4) if pos_sims else None,
        "mean_neg_cosine": round(sum(neg_sims) / len(neg_sims), 4) if neg_sims else None,
    }


def _fit_factorized_pragmatic_projection(
    x_lang: Any,
    w_prop: Any,
    proj_dim: int,
    seed: int,
) -> Any:
    """Construct a language-conditioned pragmatic projection orthogonalized against W_prop."""
    import numpy as np  # type: ignore

    rng = np.random.default_rng(seed)
    d_in = x_lang.shape[1]
    # Center language activations and project out W_prop column span before PCA/SVD basis
    q_prop, _ = np.linalg.qr(w_prop)
    x_centered = x_lang - x_lang.mean(axis=0, keepdims=True)
    x_orth = x_centered - (x_centered @ q_prop) @ q_prop.T
    _, _, vt = np.linalg.svd(x_orth, full_matrices=False)
    k = min(proj_dim, vt.shape[0])
    w_prag = np.zeros((d_in, proj_dim), dtype=np.float64)
    w_prag[:, :k] = vt[:k].T
    if k < proj_dim:
        extra = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, proj_dim - k))
        extra = extra - q_prop @ (q_prop.T @ extra)
        w_prag[:, k:] = extra
    return w_prag


def run_e1_representational_pilot(
    records: list[PolyWeaveRecord],
    features_by_record_id: dict[str, Any],
    proj_dim: int = 32,
    seed: int = 42,
    l2_reg: float = 1.0,
    alignment_steps: int = 120,
    alignment_lr: float = 0.05,
    alignment_temperature: float = 0.2,
    alignment_l2_reg: float = 0.01,
) -> dict[str, Any]:
    """Execute E1 (C0, C1, C2) with strict LOSO scenario-grouped CV and shuffled controls.

    Refuses to run on synthetic provisional records (`human_reviewed_single` or
    `independently_adjudicated` required).
    """
    import numpy as np  # type: ignore

    human_records = [r for r in records if not r.is_provisional]
    if not human_records:
        return {
            "status": "AWAITING_RESEARCHER_ANNOTATIONS",
            "executed": False,
            "reason": (
                "All records are provisional (synthetic_provisional/machine_candidate). "
                "Complete data/annotation/researcher_annotation_template.csv and import it first."
            ),
            "record_count": len(records),
            "pilot_alignment_eligible_pairs": 0,
            "canonical_adjudicated_eligible_pairs": 0,
        }

    # Verify feature alignment for every record
    missing_feats = [r.record_id for r in records if r.record_id not in features_by_record_id]
    if missing_feats:
        raise ValueError(f"Missing extracted BLT representations for record_ids: {missing_feats}")

    pilot_pairs = sorted(get_researcher_pilot_alignment_pairs(records), key=lambda p: p[0].pair_id)
    canonical_pairs = get_eligible_alignment_pairs(records)

    scenarios = sorted({r.scenario_id for r in human_records})
    if len(scenarios) < 2:
        return {
            "status": "NOT_EVALUABLE_INSUFFICIENT_SCENARIOS",
            "executed": False,
            "reason": f"LOSO validation requires >= 2 scenarios, found {len(scenarios)}",
        }

    # Fixed English candidate bank containing all exact-pair English representations
    cand_pair_ids = [p[0].pair_id for p in pilot_pairs]
    cand_prop_ids = [p[1].proposition_id for p in pilot_pairs]
    x_cand_en_bank = (
        np.stack([features_by_record_id[p[1].record_id] for p in pilot_pairs]).astype(np.float64)
        if pilot_pairs
        else None
    )

    # Map pilot exact pairs by scenario for LOSO retrieval
    pairs_by_scenario: dict[str, list[tuple[PolyWeaveRecord, PolyWeaveRecord]]] = defaultdict(list)
    for id_rec, en_rec in pilot_pairs:
        pairs_by_scenario[id_rec.scenario_id].append((id_rec, en_rec))

    pragmatic_attrs = ("directness", "register_verified", "social_relationship_verified")
    rng_ctrl = np.random.default_rng(seed + 1000)

    configs_out: dict[str, Any] = {}
    for cfg_name in ("C0", "C1", "C2"):
        fold_results: list[dict[str, Any]] = []
        all_query_results: list[dict[str, Any]] = []
        all_shuf_query_results: list[dict[str, Any]] = []
        prag_preds: dict[str, dict[str, Any]] = {
            a: {
                "y_true": [],
                "y_pred": [],
                "y_pred_shuffled": [],
                "n_total_validation": 0,
                "n_excluded_unsupported": 0,
                "by_lang": {
                    "id": {"n_total": 0, "n_evaluated": 0, "n_excluded": 0},
                    "en": {"n_total": 0, "n_evaluated": 0, "n_excluded": 0},
                },
            }
            for a in pragmatic_attrs
        }

        for fold_idx, val_scenario in enumerate(scenarios):
            train_recs = [r for r in human_records if r.scenario_id != val_scenario]
            val_recs = [r for r in human_records if r.scenario_id == val_scenario]

            # Strict zero-leakage assertion
            assert {r.scenario_id for r in train_recs}.isdisjoint({r.scenario_id for r in val_recs})

            train_pairs = [p for sc, plist in pairs_by_scenario.items() if sc != val_scenario for p in plist]
            val_pairs = pairs_by_scenario.get(val_scenario, [])

            # Shared propositional projection W_prop (matched proj_dim across C0, C1, C2)
            # C0 & C1 share a single projection space; C2 factorizes into W_prop (prop_dim) + W_prag_l (prag_dim)
            if cfg_name in ("C0", "C1"):
                prop_dim = proj_dim
                prag_dim = proj_dim
            else:
                prop_dim = max(4, proj_dim // 2)
                prag_dim = max(4, proj_dim - prop_dim)

            if len(train_pairs) >= 2:
                x_tr_id = np.stack([features_by_record_id[p[0].record_id] for p in train_pairs]).astype(np.float64)
                x_tr_en = np.stack([features_by_record_id[p[1].record_id] for p in train_pairs]).astype(np.float64)
                tr_prop_ids_id = [p[0].proposition_id for p in train_pairs]
                tr_prop_ids_en = [p[1].proposition_id for p in train_pairs]
                pos_mask_real = _build_proposition_positive_mask(
                    tr_prop_ids_id, tr_prop_ids_en, len(train_pairs)
                )

                w_prop = _fit_linear_alignment_projection(
                    x_tr_id,
                    x_tr_en,
                    proj_dim=prop_dim,
                    seed=seed + fold_idx,
                    steps=alignment_steps,
                    lr=alignment_lr,
                    l2_reg=alignment_l2_reg,
                    temperature=alignment_temperature,
                    pos_mask=pos_mask_real,
                )

                # Proposition-group-preserving shuffled control: permute proposition groups
                # so members sharing a proposition_id remain grouped together as positives
                # and are NEVER turned into negatives against each other.
                unique_tr_props = sorted(set(tr_prop_ids_id))
                if len(unique_tr_props) >= 2:
                    perm_g = rng_ctrl.permutation(len(unique_tr_props))
                    if np.array_equal(perm_g, np.arange(len(unique_tr_props))):
                        perm_g = np.roll(perm_g, 1)
                    shuf_prop_map = {
                        unique_tr_props[i]: unique_tr_props[int(perm_g[i])]
                        for i in range(len(unique_tr_props))
                    }
                    tr_prop_ids_shuf = [shuf_prop_map[pid] for pid in tr_prop_ids_id]
                    pos_mask_shuf = _build_proposition_positive_mask(
                        tr_prop_ids_shuf, tr_prop_ids_en, len(train_pairs)
                    )
                else:
                    # Only 1 unique training proposition in fold (e.g., 2-scenario unit fixture):
                    # retain single group positive mask for null control.
                    pos_mask_shuf = pos_mask_real.copy()

                w_prop_shuf = _fit_linear_alignment_projection(
                    x_tr_id,
                    x_tr_en,
                    proj_dim=prop_dim,
                    seed=seed + 500 + fold_idx,
                    steps=alignment_steps,
                    lr=alignment_lr,
                    l2_reg=alignment_l2_reg,
                    temperature=alignment_temperature,
                    pos_mask=pos_mask_shuf,
                )
            else:
                d_in = next(iter(features_by_record_id.values())).shape[0]
                rng_fb = np.random.default_rng(seed + fold_idx)
                w_prop = rng_fb.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, prop_dim))
                w_prop_shuf = w_prop.copy()

            fold_query_ranks: dict[str, int] = {}
            fold_shuf_query_ranks: dict[str, int] = {}
            if val_pairs and x_cand_en_bank is not None and len(cand_pair_ids) >= 2:
                x_va_id = np.stack([features_by_record_id[p[0].record_id] for p in val_pairs]).astype(np.float64)
                va_pair_ids = [p[0].pair_id for p in val_pairs]
                va_prop_ids = [p[0].proposition_id for p in val_pairs]
                # Transform BOTH held-out Indonesian queries AND the entire English
                # candidate bank using this fold's projection matrix only.
                fold_q = _evaluate_fold_retrieval_queries(
                    x_query_id=x_va_id,
                    query_pair_ids=va_pair_ids,
                    query_prop_ids=va_prop_ids,
                    x_cand_en=x_cand_en_bank,
                    cand_pair_ids=cand_pair_ids,
                    cand_prop_ids=cand_prop_ids,
                    w_proj=w_prop,
                )
                fold_q_shuf = _evaluate_fold_retrieval_queries(
                    x_query_id=x_va_id,
                    query_pair_ids=va_pair_ids,
                    query_prop_ids=va_prop_ids,
                    x_cand_en=x_cand_en_bank,
                    cand_pair_ids=cand_pair_ids,
                    cand_prop_ids=cand_prop_ids,
                    w_proj=w_prop_shuf,
                )
                all_query_results.extend(fold_q)
                all_shuf_query_results.extend(fold_q_shuf)
                fold_query_ranks = {q["pair_id"]: int(q["rank"]) for q in fold_q}
                fold_shuf_query_ranks = {q["pair_id"]: int(q["rank"]) for q in fold_q_shuf}

            # Build pragmatic feature maps per config
            if cfg_name in ("C0", "C1"):
                w_prag_by_lang = {"id": w_prop, "en": w_prop}
            else:
                x_id_all = np.stack(
                    [features_by_record_id[r.record_id] for r in train_recs if r.language == "id"]
                ).astype(np.float64)
                x_en_all = np.stack(
                    [features_by_record_id[r.record_id] for r in train_recs if r.language == "en"]
                ).astype(np.float64)
                w_prag_by_lang = {
                    "id": _fit_factorized_pragmatic_projection(x_id_all, w_prop, prag_dim, seed=seed + 10 + fold_idx),
                    "en": _fit_factorized_pragmatic_projection(x_en_all, w_prop, prag_dim, seed=seed + 20 + fold_idx),
                }

            fold_prag_summary: dict[str, Any] = {}
            for attr in pragmatic_attrs:
                tr_labeled = [
                    r for r in train_recs if getattr(r.pragmatic_annotations, attr) is not None
                ]
                va_labeled = [
                    r for r in val_recs if getattr(r.pragmatic_annotations, attr) is not None
                ]
                n_val_total = len(va_labeled)
                prag_preds[attr]["n_total_validation"] += n_val_total

                if cfg_name == "C0":
                    # Determine supported classes strictly from training data only (min support >= 2)
                    counts = Counter(str(getattr(r.pragmatic_annotations, attr)) for r in tr_labeled)
                    valid_classes = sorted(c for c, cnt in counts.items() if cnt >= 2)
                    valid_set = set(valid_classes)
                    va_eval = [
                        r for r in va_labeled if str(getattr(r.pragmatic_annotations, attr)) in valid_set
                    ]
                    n_excluded = n_val_total - len(va_eval)
                    for r in va_labeled:
                        prag_preds[attr]["by_lang"][r.language]["n_total"] += 1
                    if len(valid_classes) < 2 or not va_eval:
                        prag_preds[attr]["n_excluded_unsupported"] += n_val_total
                        for r in va_labeled:
                            prag_preds[attr]["by_lang"][r.language]["n_excluded"] += 1
                        fold_prag_summary[attr] = {
                            "evaluable": False,
                            "reason": (
                                "not_evaluable_insufficient_class_support"
                                if len(valid_classes) < 2
                                else "not_evaluable_no_supported_validation_samples"
                            ),
                            "supported_train_classes": valid_classes,
                            "n_val_total": n_val_total,
                            "n_val_evaluated": 0,
                            "n_val_excluded_unsupported": n_val_total,
                            "coverage": 0.0 if n_val_total > 0 else None,
                        }
                        continue

                    for r in va_eval:
                        prag_preds[attr]["by_lang"][r.language]["n_evaluated"] += 1
                    for r in va_labeled:
                        if str(getattr(r.pragmatic_annotations, attr)) not in valid_set:
                            prag_preds[attr]["by_lang"][r.language]["n_excluded"] += 1
                    prag_preds[attr]["n_excluded_unsupported"] += n_excluded

                    tr_sub = [
                        r for r in tr_labeled if str(getattr(r.pragmatic_annotations, attr)) in valid_set
                    ]
                    x_tr = np.stack([features_by_record_id[r.record_id] @ w_prop for r in tr_sub]).astype(np.float64)
                    y_tr = [str(getattr(r.pragmatic_annotations, attr)) for r in tr_sub]
                    w_cls, b_cls = _fit_ridge_classifier(x_tr, y_tr, valid_classes, l2_reg=l2_reg)

                    y_tr_shuf = list(y_tr)
                    rng_ctrl.shuffle(y_tr_shuf)
                    w_cls_s, b_cls_s = _fit_ridge_classifier(x_tr, y_tr_shuf, valid_classes, l2_reg=l2_reg)

                    # Evaluate BOTH real classifier and shuffled control on the exact same va_eval subset
                    x_va = np.stack([features_by_record_id[r.record_id] @ w_prop for r in va_eval]).astype(np.float64)
                    y_va = [str(getattr(r.pragmatic_annotations, attr)) for r in va_eval]
                    preds = _predict_ridge_classifier(x_va, w_cls, b_cls, valid_classes)
                    preds_s = _predict_ridge_classifier(x_va, w_cls_s, b_cls_s, valid_classes)

                    acc = sum(1 for yt, yp in zip(y_va, preds) if yt == yp) / len(y_va)
                    acc_s = sum(1 for yt, yp in zip(y_va, preds_s) if yt == yp) / len(y_va)
                    fold_prag_summary[attr] = {
                        "evaluable": True,
                        "supported_train_classes": valid_classes,
                        "n_val_total": n_val_total,
                        "n_val_evaluated": len(y_va),
                        "n_val_excluded_unsupported": n_excluded,
                        "coverage": round(len(y_va) / n_val_total, 4) if n_val_total > 0 else None,
                        "accuracy": round(acc, 4),
                        "shuffled_control_accuracy": round(acc_s, 4),
                    }
                    prag_preds[attr]["y_true"].extend(y_va)
                    prag_preds[attr]["y_pred"].extend(preds)
                    prag_preds[attr]["y_pred_shuffled"].extend(preds_s)
                else:
                    # Separate ID and EN pragmatic heads (C1 on shared rep; C2 on factorized pragmatic rep)
                    # Perform training class-support filtering independently per language.
                    y_va, preds, preds_s = [], [], []
                    per_lang_fold: dict[str, Any] = {}
                    n_excluded_fold = 0

                    for lang in ("id", "en"):
                        tr_l = [r for r in tr_labeled if r.language == lang]
                        va_l = [r for r in va_labeled if r.language == lang]
                        n_va_l_total = len(va_l)
                        prag_preds[attr]["by_lang"][lang]["n_total"] += n_va_l_total

                        c_l = Counter(str(getattr(r.pragmatic_annotations, attr)) for r in tr_l)
                        cls_l = sorted(c for c, cnt in c_l.items() if cnt >= 2)
                        cls_l_set = set(cls_l)
                        va_l_eval = [
                            r for r in va_l if str(getattr(r.pragmatic_annotations, attr)) in cls_l_set
                        ]

                        if len(cls_l) < 2 or not va_l_eval:
                            n_excluded_fold += n_va_l_total
                            prag_preds[attr]["by_lang"][lang]["n_excluded"] += n_va_l_total
                            per_lang_fold[lang] = {
                                "evaluable": False,
                                "supported_train_classes": cls_l,
                                "n_val_total": n_va_l_total,
                                "n_val_evaluated": 0,
                                "n_val_excluded_unsupported": n_va_l_total,
                            }
                            continue

                        n_ex_l = n_va_l_total - len(va_l_eval)
                        n_excluded_fold += n_ex_l
                        prag_preds[attr]["by_lang"][lang]["n_evaluated"] += len(va_l_eval)
                        prag_preds[attr]["by_lang"][lang]["n_excluded"] += n_ex_l

                        tr_l_sub = [
                            r for r in tr_l if str(getattr(r.pragmatic_annotations, attr)) in cls_l_set
                        ]
                        w_p = w_prag_by_lang[lang]
                        x_tr_l = np.stack([features_by_record_id[r.record_id] @ w_p for r in tr_l_sub]).astype(np.float64)
                        y_tr_l = [str(getattr(r.pragmatic_annotations, attr)) for r in tr_l_sub]
                        w_c, b_c = _fit_ridge_classifier(x_tr_l, y_tr_l, cls_l, l2_reg=l2_reg)

                        y_tr_l_s = list(y_tr_l)
                        rng_ctrl.shuffle(y_tr_l_s)
                        w_cs, b_cs = _fit_ridge_classifier(x_tr_l, y_tr_l_s, cls_l, l2_reg=l2_reg)

                        # Evaluate BOTH real classifier and shuffled control on exact same va_l_eval subset
                        x_va_l = np.stack([features_by_record_id[r.record_id] @ w_p for r in va_l_eval]).astype(np.float64)
                        y_va_l = [str(getattr(r.pragmatic_annotations, attr)) for r in va_l_eval]
                        p_l = _predict_ridge_classifier(x_va_l, w_c, b_c, cls_l)
                        ps_l = _predict_ridge_classifier(x_va_l, w_cs, b_cs, cls_l)

                        y_va.extend(y_va_l)
                        preds.extend(p_l)
                        preds_s.extend(ps_l)
                        per_lang_fold[lang] = {
                            "evaluable": True,
                            "supported_train_classes": cls_l,
                            "n_val_total": n_va_l_total,
                            "n_val_evaluated": len(y_va_l),
                            "n_val_excluded_unsupported": n_ex_l,
                        }

                    prag_preds[attr]["n_excluded_unsupported"] += n_excluded_fold
                    if not y_va:
                        fold_prag_summary[attr] = {
                            "evaluable": False,
                            "reason": "not_evaluable_insufficient_per_language_support",
                            "n_val_total": n_val_total,
                            "n_val_evaluated": 0,
                            "n_val_excluded_unsupported": n_excluded_fold,
                            "coverage": 0.0 if n_val_total > 0 else None,
                            "per_language": per_lang_fold,
                        }
                        continue

                    acc = sum(1 for yt, yp in zip(y_va, preds) if yt == yp) / len(y_va)
                    acc_s = sum(1 for yt, yp in zip(y_va, preds_s) if yt == yp) / len(y_va)
                    fold_prag_summary[attr] = {
                        "evaluable": True,
                        "n_val_total": n_val_total,
                        "n_val_evaluated": len(y_va),
                        "n_val_excluded_unsupported": n_excluded_fold,
                        "coverage": round(len(y_va) / n_val_total, 4) if n_val_total > 0 else None,
                        "accuracy": round(acc, 4),
                        "shuffled_control_accuracy": round(acc_s, 4),
                        "per_language": per_lang_fold,
                    }
                    prag_preds[attr]["y_true"].extend(y_va)
                    prag_preds[attr]["y_pred"].extend(preds)
                    prag_preds[attr]["y_pred_shuffled"].extend(preds_s)

            fold_results.append(
                {
                    "fold_scenario_held_out": val_scenario,
                    "n_train_records": len(train_recs),
                    "n_val_records": len(val_recs),
                    "n_train_exact_pairs": len(train_pairs),
                    "n_val_exact_pairs": len(val_pairs),
                    "retrieval_fold_query_ranks": fold_query_ranks,
                    "shuffled_control_fold_query_ranks": fold_shuf_query_ranks,
                    "pragmatic_fold": fold_prag_summary,
                }
            )

        # Aggregate per-query ranks computed inside each fold's single projection space
        if all_query_results:
            retrieval_summary = _aggregate_fold_retrieval_results(
                all_query_results, candidate_bank_size=len(cand_pair_ids)
            )
            retrieval_control = _aggregate_fold_retrieval_results(
                all_shuf_query_results, candidate_bank_size=len(cand_pair_ids)
            )
        else:
            retrieval_summary = {
                "evaluable": False,
                "reason": "Zero pilot exact pairs available",
                "candidate_bank_size": len(cand_pair_ids),
            }
            retrieval_control = {
                "evaluable": False,
                "reason": "Zero pilot exact pairs available",
                "candidate_bank_size": len(cand_pair_ids),
            }

        pragmatic_summary: dict[str, Any] = {}
        for attr in pragmatic_attrs:
            yt = prag_preds[attr]["y_true"]
            yp = prag_preds[attr]["y_pred"]
            yps = prag_preds[attr]["y_pred_shuffled"]
            n_tot = int(prag_preds[attr]["n_total_validation"])
            n_ex = int(prag_preds[attr]["n_excluded_unsupported"])
            cov = round(len(yt) / n_tot, 4) if n_tot > 0 else 0.0
            by_lang_cov = {
                lang: {
                    "n_total": int(d["n_total"]),
                    "n_evaluated": int(d["n_evaluated"]),
                    "n_excluded_unsupported": int(d["n_excluded"]),
                    "coverage": round(d["n_evaluated"] / d["n_total"], 4) if d["n_total"] > 0 else 0.0,
                }
                for lang, d in prag_preds[attr]["by_lang"].items()
            }
            if len(yt) < 4 or len(set(yt)) < 2:
                pragmatic_summary[attr] = {
                    "evaluable": False,
                    "n_total_validation": n_tot,
                    "n_evaluated": len(yt),
                    "n_excluded_unsupported": n_ex,
                    "coverage": cov,
                    "per_language_coverage": by_lang_cov,
                    "reason": "Insufficient evaluated samples or classes across LOSO folds",
                }
            else:
                pragmatic_summary[attr] = {
                    "evaluable": True,
                    "n_total_validation": n_tot,
                    "n_evaluated": len(yt),
                    "n_excluded_unsupported": n_ex,
                    "coverage": cov,
                    "accuracy": round(sum(1 for a, b in zip(yt, yp) if a == b) / len(yt), 4),
                    "shuffled_label_control_accuracy": round(
                        sum(1 for a, b in zip(yt, yps) if a == b) / len(yt), 4
                    ),
                    "per_language_coverage": by_lang_cov,
                }

        configs_out[cfg_name] = {
            "total_latent_dim": proj_dim,
            "propositional_retrieval_oof": retrieval_summary,
            "shuffled_pair_control_oof": retrieval_control,
            "pragmatic_preservation_oof": pragmatic_summary,
            "folds": fold_results,
        }

    return {
        "status": "COMPLETED_PILOT_EVALUATION",
        "executed": True,
        "provenance_warning": (
            "Evaluated on single-researcher pilot labels (human_reviewed_single), "
            "NOT independently adjudicated ground truth; small sample pilot only — "
            "no statistical significance or general multilingual claims."
        ),
        "hyperparameters": {
            "proj_dim": proj_dim,
            "seed": seed,
            "cv": "LOSO_by_scenario_id",
            "alignment_projection": {
                "objective": "symmetric_multi_positive_infonce_by_proposition_id_with_exact_l2_norm_jacobian",
                "steps": alignment_steps,
                "lr": alignment_lr,
                "temperature": alignment_temperature,
                "l2_reg": alignment_l2_reg,
            },
            "pragmatic_ridge_classifier": {
                "l2_reg": l2_reg,
                "min_train_class_support": 2,
                "validation_class_filter": "exclude_validation_records_with_labels_absent_from_supported_train_classes",
            },
            "retrieval_evaluation": {
                "candidate_bank_scope": "fixed_exact_pair_english_candidates",
                "candidate_bank_size": len(cand_pair_ids),
                "relevance_criterion": "proposition_id_multi_positive",
                "projection_alignment": "single_fold_projection_applied_to_query_and_full_candidate_bank",
                "shuffled_control": "proposition_group_preserving_permutation",
            },
        },
        "sample_counts": {
            "total_records": len(records),
            "human_reviewed_records": len(human_records),
            "unique_scenarios": len(scenarios),
            "pilot_exact_alignment_pairs": len(pilot_pairs),
            "unique_exact_propositions": len(set(cand_prop_ids)),
            "canonical_independently_adjudicated_pairs": len(canonical_pairs),
        },
        "configurations": configs_out,
    }
