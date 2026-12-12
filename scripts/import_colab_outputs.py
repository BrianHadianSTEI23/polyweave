#!/usr/bin/env python3
"""Import verified E1 BLT-1B Colab A100 artifacts back into local outputs/experiments/blt1b_pilot/.

Supports Option B (local VS Code connected to Google Colab Pro A100 kernel):
- `--from-notebook`: Extracts the SHA-256-verified base64 artifact bundle emitted by Cell 8
  of `notebooks/polyweave_e1_blt1b_colab_a100.ipynb` directly into local disk.
- `--from-zip`: Extracts from a downloaded `polyweave_e1_colab_outputs.zip`.
- `--clean-notebook-outputs`: Strips the large base64 output block from the `.ipynb` after
  local extraction so the Git repository stays clean and lightweight.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BEGIN_MARKER = "===POLYWEAVE_ARTIFACT_BUNDLE_BEGIN==="
END_MARKER = "===POLYWEAVE_ARTIFACT_BUNDLE_END==="

ALLOWED_ARTIFACT_NAMES: frozenset[str] = frozenset(
    {
        "inference_benchmark.json",
        "extracted_representations.npz",
        "experiment_results.json",
        "annotation_validation.json",
        "blt_patch_sequences.npz",
        "extraction_metadata.json",
    }
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_bundle_from_notebook(
    notebook_path: Path,
    dest_dir: Path,
    clean_notebook_outputs: bool = False,
) -> dict[str, Any]:
    """Parse Cell 8 base64 artifact bundle from a saved `.ipynb` and verify checksums."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    bundle_payload: dict[str, Any] | None = None
    matched_cell_idx: int | None = None

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            text_parts = out.get("text", [])
            if isinstance(text_parts, str):
                text = text_parts
            else:
                text = "".join(text_parts)
            if BEGIN_MARKER in text and END_MARKER in text:
                inner = text.split(BEGIN_MARKER, 1)[1].split(END_MARKER, 1)[0].strip()
                bundle_payload = json.loads(inner)
                matched_cell_idx = idx
                break
        if bundle_payload is not None:
            break

    if bundle_payload is None:
        raise ValueError(
            f"No '{BEGIN_MARKER}' artifact bundle found in outputs of {notebook_path}. "
            "Run Cell 8 in VS Code (connected to Colab A100) and save the notebook first."
        )

    zip_b64 = bundle_payload.get("zip_base64")
    expected_zip_sha = bundle_payload.get("zip_sha256")
    if not isinstance(zip_b64, str) or not isinstance(expected_zip_sha, str):
        raise ValueError("Malformed artifact bundle JSON: missing zip_base64 or zip_sha256")

    raw_zip = base64.b64decode(zip_b64)
    actual_zip_sha = _sha256_bytes(raw_zip)
    if actual_zip_sha != expected_zip_sha:
        raise ValueError(
            f"Artifact bundle SHA-256 mismatch: expected {expected_zip_sha}, got {actual_zip_sha}"
        )

    summary = _extract_zip_bytes(raw_zip, dest_dir, expected_files_sha=bundle_payload.get("files_sha256"))

    if clean_notebook_outputs and matched_cell_idx is not None:
        nb["cells"][matched_cell_idx]["outputs"] = [
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [
                    f"Artifacts extracted locally to {dest_dir} (bundle SHA-256: {actual_zip_sha}).\n"
                ],
            }
        ]
        notebook_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary["notebook_outputs_cleaned"] = True
    else:
        summary["notebook_outputs_cleaned"] = False

    summary["source"] = str(notebook_path)
    summary["bundle_sha256"] = actual_zip_sha
    return summary


def extract_bundle_from_zip(zip_path: Path, dest_dir: Path) -> dict[str, Any]:
    raw_zip = zip_path.read_bytes()
    summary = _extract_zip_bytes(raw_zip, dest_dir)
    summary["source"] = str(zip_path)
    summary["bundle_sha256"] = _sha256_bytes(raw_zip)
    return summary


def _extract_zip_bytes(
    raw_zip: bytes,
    dest_dir: Path,
    expected_files_sha: dict[str, str] | None = None,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if name != info.filename or name not in ALLOWED_ARTIFACT_NAMES:
                raise ValueError(f"Refusing unexpected archive entry: {info.filename!r}")
            data = zf.read(info)
            digest = _sha256_bytes(data)
            if expected_files_sha and name in expected_files_sha:
                if digest != expected_files_sha[name]:
                    raise ValueError(
                        f"Checksum mismatch for '{name}': expected {expected_files_sha[name]}, got {digest}"
                    )
            out_path = dest_dir / name
            out_path.write_bytes(data)
            extracted[name] = {"bytes": len(data), "sha256": digest, "path": str(out_path)}

    # Lightweight integrity audit of extracted JSON artifacts
    audit: dict[str, Any] = {}
    bench_file = dest_dir / "inference_benchmark.json"
    if bench_file.exists():
        b = json.loads(bench_file.read_text(encoding="utf-8"))
        audit["stage_a_status"] = b.get("status")
        audit["inference_executed"] = b.get("inference_executed")
        audit["official_model_used"] = b.get("official_model_used")
        audit["model_substituted"] = b.get("model_substituted")
        audit["peak_vram_allocated_mib"] = b.get("peak_vram_allocated_mib")

    exp_file = dest_dir / "experiment_results.json"
    if exp_file.exists():
        e = json.loads(exp_file.read_text(encoding="utf-8"))
        audit["stage_c_status"] = e.get("status")
        audit["stage_c_executed"] = e.get("executed")
        audit["sample_counts"] = e.get("sample_counts")

    return {"dest_dir": str(dest_dir), "extracted_files": extracted, "integrity_audit": audit}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import verified Colab A100 E1 artifacts into local outputs/experiments/blt1b_pilot/."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--from-notebook",
        type=Path,
        help="Path to locally saved notebook containing Cell 8 artifact bundle output.",
    )
    src.add_argument(
        "--from-zip",
        type=Path,
        help="Path to downloaded polyweave_e1_colab_outputs.zip.",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "experiments" / "blt1b_pilot",
    )
    parser.add_argument(
        "--clean-notebook-outputs",
        action="store_true",
        help="Strip the raw base64 bundle from the notebook after successful local extraction.",
    )
    args = parser.parse_args()

    if args.from_notebook is not None:
        summary = extract_bundle_from_notebook(
            args.from_notebook,
            args.dest_dir,
            clean_notebook_outputs=args.clean_notebook_outputs,
        )
    else:
        summary = extract_bundle_from_zip(args.from_zip, args.dest_dir)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
