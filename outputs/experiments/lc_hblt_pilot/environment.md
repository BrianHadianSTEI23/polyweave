# Experiment E2 (`LC-HBLT`) Execution Environment & Configuration Record

**Updated Timestamp:** `2026-12-13`  
**Repository:** `BrianHadianSTEI23/polyweave` (`main`, starting commit `2c032ef`)  
**Raw Machine-Readable Record:** `outputs/experiments/lc_hblt_pilot/experiment_results.json`

---

## 1. Local CPU Execution Environment

| Component | Measured Value |
| :--- | :--- |
| **Execution Device** | `cpu` (strictly local CPU execution; no remote GPU or BLT-1B reload used) |
| **Measured Local CPU (`lscpu`)** | `12th Gen Intel(R) Core(TM) i5-12500H` (`x86_64`, `16` logical CPUs; pinned to `torch.set_num_threads(1)` for deterministic tiny-tensor execution) |
| **System RAM / Swap** | `7.48 GiB` RAM / `12.0 GiB` swap |
| **Dedicated Project Venv (Outside Repo)** | `/home/brian-hadian/.cache/polyweave_blt/.venv` |
| **Python / PyTorch / NumPy / Pytest** | `Python 3.13.18`, `torch==2.14.1+cu126`, `pytest==9.2.0` |
| **Determinism** | `seed = 42` (`random`, `numpy`, `torch`, `torch.use_deterministic_algorithms(True)`) |

---

## 2. Fixed Pre-Registered E2 Configuration (`LCHBLTConfig`, No Hyperparameter Sweeping)

| Parameter | Fixed Value | Role |
| :--- | :---: | :--- |
| Byte vocabulary | `256` (`0..255` UTF-8) | Shared Level-0 byte embedding table `E_b ∈ R^{256 × 32}` |
| `d_byte` / `d_lang` / `d_local` | `32` / `16` / `32` | Level-0 shared encoder + language FiLM adapter |
| `d_level1_shared` / `d_level1_specific` | `16` / `16` | Level-1 factorized patch latents `z_l^(1)` |
| `d_prop` / `d_prag` | `16` / `16` | Level-2 factorized communicative latents `z_l^(2)` |
| `ByteFlat` hidden / latent dim | `64` / `32` | Parameter-comparable flat baseline |
| Patching proxy | Training-fold bigram byte-surprisal (`quantile=0.65`, nominal boundary target `max_patch_bytes=8`, UTF-8 codepoint-start boundaries only) | Explicit H1 proxy (NOT `facebook/blt-entropy`). Because splits trigger at UTF-8 codepoint starts when `(idx - patch_start) >= 8`, a trailing multibyte character starting at offset `< 8` is kept intact rather than split, allowing observed maximum patch sizes of `8` bytes (ID) and `10` bytes (EN, e.g., 7 ASCII bytes + 3-byte `“` or `—`). |
| Optimizer / Schedule | `AdamW(lr=3e-3, weight_decay=1e-2)`, `epochs=40`, `grad_clip=1.0` | Identical across all 4 variants and all 6 LOSO folds |
| Objective coefficients | `lambda_hier=0.5` (`0.0` in `LC-HBLT-NoHier`), `alpha_content=1.0`, `beta_pragmatic=1.0`, `gamma_reg=0.2`, `temperature=0.2` | Fixed pre-registered coefficients |
| Pragmatic class-support filter | `min_train_class_support=2`, training-only (per language for LC-HBLT, pooled for ByteFlat) | Identical to E1 (`2c032ef`) |
| Validation protocol | 6-fold Leave-One-Scenario-Out (`LOSO`) over `data/annotation/researcher_annotated_pilot.jsonl` | Zero scenario, pair, or proposition leakage |

---

## 3. Preserved E1 & Dataset Integrity Checksums (Unchanged)

| Preserved Artifact | SHA-256 |
| :--- | :--- |
| `outputs/experiments/blt1b_pilot/extracted_representations.npz` | `753cb7d5165114c1e3f37b8bd78b15ea7cf2d209ca10ae5f8769b9838f22f634` |
| `outputs/experiments/blt1b_pilot/inference_benchmark.json` | `b0e86164a7b07403653215601d55847ea2f4dbccd4a4af842d58ccfa8189dc0a` |
| `outputs/experiments/blt1b_pilot/experiment_results.json` | `b7e9b534c09391a1b781db6b66b7a635f016cfba710ed953fc1580063d4c035f` |
| `data/seed/id_en_pragmatic_seed.jsonl` | `f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842` |
| `data/annotation/researcher_annotated_pilot.jsonl` | `2e093a2c5315db66c26bfc0ba3c6058d6255058952f932b6dcf3b6db6656a875` |
