# Hardware, Software, and Official BLT-1B Preflight Environment Report

**Updated Timestamp:** `2026-12-13T03:55+07:00` (`2026-12-12T20:55:24Z`)  
**Repository:** `BrianHadianSTEI23/polyweave` (`main`)  
**Raw Machine-Readable Record:** `outputs/experiments/blt1b_pilot/inference_benchmark.json`

---

## 1. Host Hardware Measurements (Post Storage Cleanup)

| Component | Measured Value |
| :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop GPU` |
| **VRAM (Total / Used / Free)** | `4,096 MiB` total / `150 MiB` used / **`3,621 MiB` free** |
| **NVIDIA Driver / CUDA Driver** | Driver `595.99.02` / CUDA Driver `13.2` |
| **CPU** | `12th Gen Intel(R) Core(TM) i5-12500H` (12 cores / 16 logical threads) |
| **System RAM** | `7.48 GiB` total (`3.38–3.8 GiB` available) |
| **Swap** | `12.0 GiB` total (`8.95 GiB` free) |
| **Disk Space (`/`, `/dev/nvme1n1p5`)** | `439.21 GiB` total / `408.28 GiB` used / **`11 GiB` available (`df -h`)** (`10.38 GiB` via `statvfs` after installing isolated BLT venv) |

---

## 2. Dedicated Isolated BLT Environment (Outside Git Repository)

Created without modifying global Python or `project-haphaestus`:

- **Official BLT Clone:** `/home/brian-hadian/.cache/polyweave_blt/blt` (`https://github.com/facebookresearch/blt`, commit `9774ed4fcc78313f9f218295f3d7e4decdadf2ae`)
- **Isolated Virtual Environment:** `/home/brian-hadian/.cache/polyweave_blt/.venv`
  - `Python 3.13.18`
  - `torch==2.14.1+cu126` (`cuda_available: True`, CUDA runtime `12.6`)
  - `xformers==0.0.36`, `mslk==1.1.1+cu126`
  - `blt==0.1.0` (editable install from official clone)
  - `huggingface-hub==0.30.2`, `safetensors==0.8.0`, `omegaconf`, `pydantic`, `pyarrow`, `s3fs`, `blobfile`, `orjson`, `numpy`, `scipy`, `pytest==9.2.0`
- **Observed Upstream ABI Incompatibility:** Importing `bytelatent.model.blt` or `bytelatent.hf` triggers `bytelatent/distributed.py:49-54`, which unconditionally references `torch.ops.xformers_flash.flash_fwd.default` and `torch.ops.xformers.efficient_attention_forward_cutlass.default` at import time (`AttributeError` under `torch==2.14.1+cu126` + `xformers==0.0.36`; upstream `pyproject.toml` pins Python `3.12`, `torch==2.6.0.dev20241112`, and source-compiled `xformers@de742ec3d64bd83b1184cc043e541f15d270c148`).

---

## 3. Official Meta BLT-1B & Entropy Checkpoint Audit

| Official Resource | Access Status | Local Cache | Exact Size |
| :--- | :--- | :---: | :---: |
| `facebook/blt-1b` | **`gated: "manual"`** (`GatedRepoError: HTTP 401 Client Error`) | Not cached | **`9.466 GB`** (`model.safetensors`: `9,067.81 MB`, `entropy_model/consolidated*.pth`: `~199 MB`) |
| `facebook/blt-entropy` | **`gated: "manual"`** (`GatedRepoError: HTTP 401 Client Error`) | Not cached | **`0.199 GB`** (`model.safetensors`: `199.04 MB`) |
| **Hugging Face Auth on Host** | **`hf_auth_present: false`** (`LocalTokenNotFoundError`; no token at `~/.cache/huggingface/token`, `~/.huggingface/token`, or env vars) | — | — |

---

## 4. Remaining Blockers Before Stage A Can Execute

1. **Missing Hugging Face Gated Auth (`BLOCKED_HF_GATED_ACCESS_MISSING_AUTH`):** User must have Meta access approval on `https://huggingface.co/facebook/blt-1b` and `https://huggingface.co/facebook/blt-entropy` and run `huggingface-cli login` (or set `HF_TOKEN`).
2. **Upstream `bytelatent` ↔ `xformers` ABI Mismatch:** `bytelatent/distributed.py:49-54` fails at import time without upstream's pinned `torch==2.6.0.dev20241112` + `xformers@de742ec3` build (or a Python 3.12 environment built from upstream's `uv.lock`).
3. **Tight Disk & Memory Ceiling:** `10.38 GiB` free disk leaves almost no buffer above the `9.665 GB` combined checkpoints (`BLOCKED_INSUFFICIENT_DISK_SPACE`), and `9.07 GB` `model.safetensors` exceeds both RTX 3050's `3,621 MiB` free VRAM and the host's `7.48 GiB` physical RAM (forcing heavy swap usage even on CPU).
