# Hardware, Software, and Official BLT-1B Execution Environment Report

**Updated Timestamp:** `2026-12-13T05:34+07:00`  
**Repository:** `BrianHadianSTEI23/polyweave` (`main`)  
**Raw Machine-Readable Records:**
- Stage A (Cloud A100 Inference): `outputs/experiments/blt1b_pilot/inference_benchmark.json`
- Stage C (Local CPU Evaluation on Saved Features): `outputs/experiments/blt1b_pilot/experiment_results.json`

---

## 1. Separation of Execution Environments Across Pilot Stages

| Pilot Stage | Execution Environment | Notes |
| :--- | :--- | :--- |
| **Stage A (Frozen Official BLT-1B Inference & Feature Extraction)** | External **Google Colab Pro** (`NVIDIA A100-SXM4-40GB`, `39.49 GiB` VRAM) accessed from local VS Code | Official `facebook/blt-1b` + `facebook/blt-entropy` ran in `torch.bfloat16`; saved `extracted_representations.npz` (`24` records) was imported and SHA-256 verified locally. **Does NOT establish local RTX 3050 compatibility.** |
| **Stage B (Researcher Annotations)** | Local workstation (`data/annotation/researcher_annotation_template.csv` → `researcher_annotated_pilot.jsonl`) | Single-researcher pilot labels (`native_review_status = "human_reviewed_single"`), `0` validation errors. |
| **Stage C (Corrected E1 C0/C1/C2 Evaluation)** | Local workstation CPU (`12th Gen Intel(R) Core(TM) i5-12500H`) via `/home/brian-hadian/.cache/polyweave_blt/.venv/bin/python` | Executed `scripts/run_blt1b_pilot.py --stage evaluate` on the saved Stage A `extracted_representations.npz` without reloading BLT-1B. |

---

## 2. Intended Hardware Target vs. Actual Measured Local Workstation

The original pilot task specification described a target machine with an **Intel Core Ultra 7** CPU and an **NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)**. Direct inspection of the actual local workstation (`lscpu`, `nvidia-smi`, `/proc/meminfo`, `df`) shows a different CPU model:

| Component | Intended Target (Task Spec) | Actual Measured Local Workstation (`lscpu` / `nvidia-smi`) |
| :--- | :--- | :--- |
| **CPU** | `Intel Core Ultra 7` | **`12th Gen Intel(R) Core(TM) i5-12500H`** (`x86_64`, `16` logical CPUs, verified via `lscpu`) |
| **GPU** | `NVIDIA RTX 3050 Laptop GPU` (`4 GB` VRAM) | **`NVIDIA GeForce RTX 3050 Laptop GPU`** (`4,096 MiB` total / `150 MiB` used / `3,621 MiB` free VRAM; Driver `595.99.02`, CUDA Driver `13.2`) |
| **System RAM / Swap** | Not specified | `7.48 GiB` RAM (`3.38–3.8 GiB` available) / `12.0 GiB` swap (`8.95 GiB` free) |
| **Disk Space (`/`)** | Not specified | `439.21 GiB` total / `11 GiB` available (`10.38 GiB` via `statvfs`) |
| **Local Isolated BLT Venv (Outside Git Repo)** | Dedicated project venv | `/home/brian-hadian/.cache/polyweave_blt/.venv` (`Python 3.13.18`, `torch==2.14.1+cu126`, `xformers==0.0.36`, `blt==0.1.0` from `/home/brian-hadian/.cache/polyweave_blt/blt` commit `9774ed4`, `pytest==9.2.0`) |

**RTX 3050 Compatibility Statement:** Official `facebook/blt-1b` (`model.safetensors = 9,067.81 MB`, including 6 hash n-gram tables of `500,002 × 1024`) plus `facebook/blt-entropy` required **`26,441.55 MiB` peak allocated VRAM** (`26,524.00 MiB` reserved) in `bf16` on the external Colab A100. Therefore, **the Colab A100 run does NOT establish RTX 3050 compatibility**; local 4 GB VRAM execution of official `facebook/blt-1b` remains infeasible under this setup.

---

## 3. External Cloud GPU Environment (Stage A Executed Once, Reused Locally)

| Component | Measured Value |
| :--- | :--- |
| **GPU** | `NVIDIA A100-SXM4-40GB` (`39.49 GiB` total VRAM) |
| **Python / PyTorch / CUDA** | `Python 3.13.16` / `torch 2.11.0+cu130` / CUDA runtime `13.0` (`cuda_available: True`) |
| **Disk Space (`/`)** | `235.41 GiB` free / `235.68 GiB` total |
| **Official BLT Codebase** | `https://github.com/facebookresearch/blt` (`bytelatent`, registered directly on `sys.path` / `.pth`) |
| **Official Checkpoints Loaded** | `facebook/blt-1b` (`9.466 GB`, `gated: manual`, approved) + `facebook/blt-entropy` (`0.199 GB`, `gated: manual`, approved) |
| **Model Substituted?** | **`false`** (official Meta BLT-1B and BLT entropy checkpoints only) |
| **Precision & Placement** | `torch.bfloat16` on `cuda` (`NVIDIA A100-SXM4-40GB`), batch size `1`, `torch.inference_mode()`, all backbone parameters frozen (`requires_grad=False`) |
| **Attention Configuration** | Self-attention: PyTorch `sdpa` (`BLT_SUPPRESS_ATTN_ERROR=1`, equivalent to causal `block_causal`/`local_block_causal` for single short utterances `< 512` bytes with no internal EOS boundaries); Cross-attention: official `cross_attn_use_flex_attention=True` via native PyTorch `torch.compile(flex_attention, dynamic=True)` (`BlockMask`) |
| **Model Load Time** | `36.657 s` |
| **Peak GPU Memory (Allocated / Reserved)** | **`26,441.55 MiB` allocated** / **`26,524.00 MiB` reserved** (~`25.82 GiB`) |
| **Inference Latency (`n = 24`)** | First 3 utterances (`torch.compile` JIT warmup): `8,050.85 ms`, `13,210.94 ms`, `11,246.03 ms`; Steady-state (`REC-004`..`REC-024`, `n = 21`): **`74.91 ± 3.34 ms`** (`min 71.17 ms`, `max 85.86 ms`; overall median `74.53 ms`, overall mean `1,420.03 ms`) |
| **Ephemeral Credential Handling** | Entered via `getpass.getpass()` in VM memory only; `~/.cache/huggingface/token` removed at end of Cell 8; notebook outputs cleared locally before commit |

---

## 4. Saved Stage A & Stage B Artifact Integrity Checksums (SHA-256, Preserved Unchanged)

| Artifact | SHA-256 |
| :--- | :--- |
| `outputs/experiments/blt1b_pilot/extracted_representations.npz` | `753cb7d5165114c1e3f37b8bd78b15ea7cf2d209ca10ae5f8769b9838f22f634` |
| `outputs/experiments/blt1b_pilot/inference_benchmark.json` | `b0e86164a7b07403653215601d55847ea2f4dbccd4a4af842d58ccfa8189dc0a` |
| `outputs/experiments/blt1b_pilot/annotation_validation.json` | `1d52a75b8d42436d3f6dac85836e562daae4312c557190ed00773ab76556d9f6` |
| `data/seed/id_en_pragmatic_seed.jsonl` | `f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842` |
| `data/annotation/researcher_annotated_pilot.jsonl` | `2e093a2c5315db66c26bfc0ba3c6058d6255058952f932b6dcf3b6db6656a875` |
