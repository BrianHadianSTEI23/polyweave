# Hardware, Software, and Official BLT-1B Execution Environment Report

**Updated Timestamp:** `2026-12-13T05:17+07:00`  
**Repository:** `BrianHadianSTEI23/polyweave` (`main`)  
**Execution Mode:** Option B — Local VS Code notebook ([polyweave_e1_blt1b_colab_a100.ipynb](../../../notebooks/polyweave_e1_blt1b_colab_a100.ipynb)) connected to Google Colab Pro A100 runtime; all secrets kept strictly in ephemeral VM memory and never stored in Colab Secrets or Git; all final artifacts imported and SHA-256 verified locally.  
**Raw Machine-Readable Record:** `outputs/experiments/blt1b_pilot/inference_benchmark.json`

---

## 1. Cloud GPU Execution Environment (Stage A & Stage C Executed)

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

## 2. Local Host Hardware Preflight (Why A100 Was Required)

| Component | Measured Value |
| :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop GPU` |
| **VRAM (Total / Used / Free)** | `4,096 MiB` total / `150 MiB` used / `3,621 MiB` free |
| **NVIDIA Driver / CUDA Driver** | Driver `595.99.02` / CUDA Driver `13.2` |
| **CPU** | `12th Gen Intel(R) Core(TM) i5-12500H` (12 cores / 16 logical threads) |
| **System RAM / Swap** | `7.48 GiB` RAM (`3.38–3.8 GiB` available) / `12.0 GiB` swap (`8.95 GiB` free) |
| **Disk Space (`/`)** | `439.21 GiB` total / `11 GiB` available (`10.38 GiB` via `statvfs`) |
| **Local Isolated BLT Venv (Outside Git Repo)** | `/home/brian-hadian/.cache/polyweave_blt/.venv` (`Python 3.13.18`, `torch==2.14.1+cu126`, `xformers==0.0.36`, `blt==0.1.0` from `/home/brian-hadian/.cache/polyweave_blt/blt` commit `9774ed4`, `pytest==9.2.0`) |

**Empirical Confirmation of Hardware Constraint:** Official `facebook/blt-1b` (`model.safetensors = 9,067.81 MB`, including 6 hash n-gram tables of `500,002 × 1024`) plus `facebook/blt-entropy` required **`26,441.55 MiB` peak allocated VRAM** in `bf16` on the A100 — confirming that local execution on the `4,096 MiB` RTX 3050 / `7.48 GiB` RAM host was infeasible without offloading to Colab Pro A100.

---

## 3. Imported Artifact Integrity Checksums (SHA-256)

Imported via `scripts/import_colab_outputs.py` from bundle `sha256: 5f5ffcb5257eeebe69bf913d0b3674ac075f91dacfc8e4d1d3b2e64adae51dfa`:

| Artifact | Size | SHA-256 |
| :--- | :---: | :--- |
| `outputs/experiments/blt1b_pilot/inference_benchmark.json` | `14,784 B` | `b0e86164a7b07403653215601d55847ea2f4dbccd4a4af842d58ccfa8189dc0a` |
| `outputs/experiments/blt1b_pilot/extracted_representations.npz` | `296,408 B` | `753cb7d5165114c1e3f37b8bd78b15ea7cf2d209ca10ae5f8769b9838f22f634` |
| `outputs/experiments/blt1b_pilot/experiment_results.json` | `16,905 B` | `c46dc40b102d9fa3028a9451e90a6cf8f88dd5c646df79c088d716da39f5d5bf` |
| `outputs/experiments/blt1b_pilot/annotation_validation.json` | `624 B` | `1d52a75b8d42436d3f6dac85836e562daae4312c557190ed00773ab76556d9f6` |
