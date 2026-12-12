# Hardware, Software, and Official BLT-1B Preflight Environment Report

**Measured Timestamp:** `2026-12-13T03:02–03:07+07:00` (`2026-12-12T20:07:51Z`)  
**Repository:** `BrianHadianSTEI23/polyweave` (base commit `395fc1e193941bccb5844b6c61f3737557d0ef77`, branch `main`)  
**Raw Machine-Readable Record:** `outputs/experiments/blt1b_pilot/inference_benchmark.json`

---

## 1. Host Hardware Measurements

| Component | Measured Value |
| :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop GPU` |
| **VRAM (Total / Used / Free)** | `4,096 MiB` total / `150 MiB` used (desktop/browser) / **`3,621 MiB` free** |
| **NVIDIA Driver / CUDA Driver** | Driver `595.99.02` / CUDA Driver `13.2` |
| **CPU** | `12th Gen Intel(R) Core(TM) i5-12500H` (12 cores / 16 logical threads) *(note: differs from prompt assumption of Intel Core Ultra 7)* |
| **System RAM** | `7.48 GiB` total (`0.87–1.41 GiB` available during preflight) |
| **Swap** | `11–12 GiB` total (`~6.0–6.23 GiB` free) |
| **Disk Space (`/`, `/dev/nvme1n1p5`)** | `439.21 GiB` total / `406.41 GiB` used / **`8.8 GiB` non-root available (`df -h`)** (`12.25 GiB` unreserved blocks via `statvfs`, 98% full) |

---

## 2. Python & Software Environment

- **System Python:** `Python 3.10.12` (`/usr/bin/python3`) — runs all dataset validation, export, and import scripts using standard library only.
- **Read-Only Reference PyTorch Inspection (`project-haphaestus` venv, NOT modified):** `Python 3.13.18`, `PyTorch 2.14.1+cu126`, `CUDA available: True`, `CUDA runtime: 12.6`, `pytest 9.2.0`.
- **Official BLT Package (`facebookresearch/blt` / `bytelatent`):** Not installed (`bytelatent_installed: false`, `xformers_installed: false`). Upstream README pins `xformers` source commit `de742ec3d64bd83b1184cc043e541f15d270c148` and notes instructions are tested on H100 GPUs.
- **Dedicated Project Environment Policy:** No global environment or other project's virtual environment was modified. No large checkpoint download or `xformers` source build was forced onto the 98%-full disk while Hugging Face gated access is unauthenticated.

---

## 3. Official Meta BLT-1B & Entropy Checkpoint Audit

Queried via public Hugging Face API metadata (`?blobs=true`, zero tokens exposed):

| Official Resource | Access Status | Local Cache | Exact Repository Size | Key Weight Files |
| :--- | :--- | :---: | :---: | :--- |
| `facebook/blt-1b` | **`gated: "manual"`** (`HTTP 401` on `config.json` unauthenticated) | Not cached | **`9.466 GB`** (`9,465,968,024` bytes) | `model.safetensors` (**`9,067.81 MB`**), `entropy_model/consolidated.pth` (`199.06 MB`), `entropy_model/consolidated_with_rope.pth` (`199.07 MB`) |
| `facebook/blt-entropy` | **`gated: "manual"`** | Not cached | **`0.199 GB`** (`199,041,595` bytes) | `model.safetensors` (`199.04 MB`) |
| **Hugging Face Auth on Host** | **`hf_auth_present: false`** (no `~/.cache/huggingface/token`, `HF_TOKEN`, or `HUGGING_FACE_HUB_TOKEN`) | — | — | — |

---

## 4. Exact Feasibility & Blocker Assessment for RTX 3050 Laptop

1. **Hard Blocker 1 — Missing Hugging Face Gated Approval / Token (`BLOCKED_HF_GATED_ACCESS_MISSING_AUTH`):** Both `facebook/blt-1b` and `facebook/blt-entropy` require manual Meta access approval on Hugging Face and return `HTTP 401` unauthenticated; neither checkpoint is cached locally.
2. **Hard Blocker 2 — Official `bytelatent` + `xformers` Package Not Installed (`BLOCKED_BYTELATENT_NOT_INSTALLED`):** Requires installing `facebookresearch/blt` and its pinned `xformers` commit in a dedicated virtual environment outside the Git repository.
3. **Hardware Constraint 1 — Checkpoint Size vs. RTX 3050 4 GB VRAM (`WARNING_VRAM_BELOW_BLT1B_CHECKPOINT_SIZE`):** Crucially, `facebook/blt-1b/model.safetensors` is **`9.07 GB`** (not ~2 GB), because BLT stores large hash $n$-gram embedding tables (`encoder_hash_tok_embedding`) alongside the ~1B transformer weights. Full GPU placement cannot fit inside `3,621 MiB` free VRAM (`4,096 MiB` total) without custom CPU-offloading of the hash $n$-gram embedding tables.
4. **Hardware Constraint 2 — Low System RAM & Disk Headroom (`WARNING_LOW_SYSTEM_RAM_FOR_CPU_OFFLOAD`):** With only `7.48 GiB` total system RAM (`~0.9–1.4 GiB` available, `~6.0 GiB` free swap) and `8.8 GiB` non-root free disk space on `/`, downloading `9.67 GB` of weights and loading `9.07 GB` onto CPU risks exhausting disk space and triggering OOM/swap thrashing on this laptop.
5. **Recommended Execution Path for Stage A:** Request/approve Hugging Face access for `facebook/blt-1b` and `facebook/blt-entropy`, then execute `scripts/run_blt1b_pilot.py --stage extract` on a machine (or cloud GPU instance, e.g., single 16–24 GB VRAM GPU with $\ge 24$ GB RAM and $\ge 25$ GB free disk) with `facebookresearch/blt` installed in a dedicated virtual environment, or after freeing $\ge 20$ GB disk space locally and validating CPU-offloaded hash embedding placement.
