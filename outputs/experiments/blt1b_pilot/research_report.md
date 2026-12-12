# PolyWeave — BLT-1B Experimental Pilot Report (`E1`)

**Experiment ID:** `E1 — Frozen BLT-1B Representational Separation Pilot`  
**Updated:** `2026-12-13`  
**Backbone Specified:** Official Meta `facebook/blt-1b` + `facebook/blt-entropy` (`facebookresearch/blt`)  
**Current Execution Status:**
- **Stage B (Researcher Annotation Validation & Import):** **EXECUTED & PASSED** (`12/12` pairs / `24/24` records imported with `0` errors to `data/annotation/researcher_annotated_pilot.jsonl`; **`9` exact pairs** admitted to `E1` pilot alignment, **`3` partial pairs** retained for pragmatic analysis only; canonical independently adjudicated count remains **`0`**).
- **Isolated Official BLT Environment Setup & Preflight:** **EXECUTED** (`/home/brian-hadian/.cache/polyweave_blt/.venv` created with official `facebookresearch/blt` commit `9774ed4`, `torch==2.14.1+cu126`, `xformers==0.0.36`).
- **Stage A (Official BLT-1B Inference & Feature Extraction):** **BLOCKED — NOT EXECUTED** (`GatedRepoError: 401` on `facebook/blt-1b` and `facebook/blt-entropy` due to missing Hugging Face login/approval, upstream `bytelatent/distributed.py` `xformers` op ABI mismatch on PyTorch `2.14.1`, and `10.38 GiB` free disk / `3,621 MiB` free VRAM vs. `9.67 GB` weights). **No substitute model was loaded and zero inference metrics were fabricated.**
- **Stage C (Supervised E1 C0 / C1 / C2 Evaluation):** **IMPLEMENTED & UNIT-TESTED; BLOCKED ON STAGE A FROZEN BLT-1B FEATURES** (researcher annotations are ready!).

---

## 1. Background and Research Motivation

PolyWeave investigates whether multilingual byte-level language modeling benefits from separating reusable low-level UTF-8 byte computation from language-conditioned linguistic interpretation and selectively shared higher-level representations. The Byte Latent Transformer (BLT; Pagnoni et al., ACL 2025) replaces fixed subword tokenization with entropy-based dynamic byte patching, while recent 2026 empirical studies (Nasim et al., Findings of EMNLP 2026; Liu, Yang, & Wang, ACL 2026) document implicit pragmatic adaptation deficits and cultural-distance bottlenecks in cross-lingual transfer.

Experiment `E1` probes whether a **frozen pretrained official BLT-1B** backbone already preserves separable cross-lingual propositional content and language-/context-specific pragmatic distinctions across Indonesian (`id`) and English (`en`).

---

## 2. Purpose and Hypotheses Tested

Primary question for `E1`:

> **Can a pretrained byte-level language model's representations preserve shared propositional content across Indonesian–English pairs while retaining language- and context-specific pragmatic information?**

`E1` is a bounded representational pilot probing the feasibility behind **H2** and **H3** using frozen BLT-1B representations and lightweight downstream projection heads. It does not implement full LC-HBLT or test **H1** or **H4**.

---

## 3. BLT-1B Implementation and Hardware Configuration

Full measured telemetry is recorded in [`environment.md`](environment.md) and [`inference_benchmark.json`](inference_benchmark.json).

- **Host Hardware (Post Storage Cleanup):** `12th Gen Intel(R) Core(TM) i5-12500H` (16 threads), `7.48 GiB` RAM (`3.38 GiB` available, `8.95 GiB` free swap), `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,096 MiB` total / `3,621 MiB` free VRAM, Driver `595.99.02`, CUDA Driver `13.2`), and `10.38 GiB` free disk (`df -h`: `11G`).
- **Isolated BLT Installation (Outside Repo):** Cloned official `facebookresearch/blt` (`9774ed4`) into `/home/brian-hadian/.cache/polyweave_blt/blt` and installed `blt==0.1.0`, `torch==2.14.1+cu126`, `xformers==0.0.36`, `huggingface-hub==0.30.2`, `safetensors==0.8.0` into `/home/brian-hadian/.cache/polyweave_blt/.venv`.
- **Exact Stage A Blockers Observed:**
  1. `GatedRepoError: 401 Client Error` on both `facebook/blt-1b` (`9.466 GB`, `gated: manual`) and `facebook/blt-entropy` (`0.199 GB`, `gated: manual`) — no HF token configured (`LocalTokenNotFoundError`).
  2. `AttributeError: '_OpNamespace' 'xformers' object has no attribute 'efficient_attention_forward_cutlass'` triggered at import time by `bytelatent/distributed.py:49-54` under `torch==2.14.1+cu126` + `xformers==0.0.36` (upstream pins Python `3.12` + `torch==2.6.0.dev20241112` + source-compiled `xformers@de742ec3`).
  3. Disk & memory ceiling: `9.07 GB` `model.safetensors` leaves minimal margin inside `10.38 GiB` free disk and exceeds both RTX 3050 VRAM (`3,621 MiB` free) and physical RAM (`7.48 GiB`).

---

## 4. Dataset and Annotation Provenance (Stage B Completed)

- **Original Synthetic Seed Preserved Unchanged:** `data/seed/id_en_pragmatic_seed.jsonl` (`SHA-256: f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`, all `24` records remain `synthetic_provisional`).
- **Completed Researcher Annotation Import (`annotation_validation.json` & `researcher_dataset_summary.json`):**
  - **Source CSV:** `data/annotation/researcher_annotation_template.csv` (`12` rows, `0` row errors, `0` global errors).
  - **Imported Dataset:** `data/annotation/researcher_annotated_pilot.jsonl` (`24` records: `12 id`, `12 en`, `6` scenarios, `12` pairs; all `24` labeled `native_review_status="human_reviewed_single"`).
  - **Propositional Equivalence Breakdown:**
    - **`9` `exact` pairs** admitted by `get_researcher_pilot_alignment_pairs()` (`PAIR-001`, `PAIR-003`, `PAIR-004`, `PAIR-005`, `PAIR-006`, `PAIR-007`, `PAIR-008`, `PAIR-011`, `PAIR-012` across 5 scenarios: `SCN-001`, `SCN-002`, `SCN-003`, `SCN-004`, `SCN-006`).
    - **`3` `partial` pairs** automatically excluded from exact propositional alignment training and retained for pragmatic analysis (`PAIR-002`, `PAIR-009`, `PAIR-010`).
    - **`0` `non_equivalent` / `uncertain` pairs**.
  - **Researcher Text Revisions Preserved With Provenance (`5` utterances revised):** `PAIR-002` (EN), `PAIR-004` (EN), `PAIR-007` (ID), `PAIR-009` (ID), and `PAIR-010` (ID); original seed texts retained in `original_seed_text` JSON notes; `2,461` Unicode chars / `2,573` UTF-8 bytes (`23` multibyte records, `59` verified UTF-8 marker spans).
  - **Canonical Independently Adjudicated Gate Unchanged:** `get_eligible_alignment_pairs()` returns **`0/12`** pairs on `researcher_annotated_pilot.jsonl`.

---

## 5. Experimental Methods and Controls (`E1`)

Implemented in `src/polyweave/blt_pilot.py` and `scripts/run_blt1b_pilot.py`:
- **Primary Representation (Stage A):** Frozen `blt_model.global_transformer` mean-pooled patch representation (secondary diagnostic: `local_encoder` byte representation), batch size `1`, `torch.inference_mode()`.
- **Configurations (Stage C, matched total latent dimension `proj_dim`):**
  - `C0`: Shared projection + common Indonesian/English pragmatic head.
  - `C1`: Shared projection + separate Indonesian and English pragmatic heads.
  - `C2`: Factorized shared propositional projection (trained on the `9` exact pilot pairs via symmetric InfoNCE) + orthogonalized language-conditioned pragmatic projections.
- **Validation & Controls:** Leave-One-Scenario-Out (`LOSO`) grouped by `scenario_id` (zero scenario leakage), cross-lingual retrieval (`Recall@1`, `Recall@5` when $n \ge 5$, `MRR`, pos/neg cosine similarity) + shuffled-pair control, pragmatic preservation (`directness`, `register_verified`, `social_relationship_verified` gated on class support) + shuffled-label control.

---

## 6. Results

### 6.1 Actually Executed
1. **Stage B Annotation Import (`scripts/import_researcher_annotations.py`):** **PASSED (`exit code 0`)** — `valid: true`, `24` records imported as `human_reviewed_single`, `9/12` pairs admitted by `get_researcher_pilot_alignment_pairs()`, `3/12` partial pairs (`PAIR-002`, `PAIR-009`, `PAIR-010`) excluded from alignment, `0/12` pairs admitted by canonical `get_eligible_alignment_pairs()`.
2. **Stage A Preflight & Isolated BLT Venv Audit (`scripts/run_blt1b_pilot.py --stage extract`):** **Executed; exited with code `2` (`BLOCKED_CANNOT_LOAD_OFFICIAL_BLT1B`)** documenting exact HF `GatedRepoError 401`, `bytelatent/distributed.py` `xformers` op mismatch, and disk/VRAM/RAM constraints.
3. **Full Automated Test Suite (`/home/brian-hadian/.cache/polyweave_blt/.venv/bin/python -m pytest -v`):** **`35 passed, 0 failed, 0 skipped`** (`1.12s`).

### 6.2 Blocked (Not Executed)
- **Stage A Frozen BLT-1B Inference & Feature Extraction (`extracted_representations.npz`):** Blocked pending HF gated login/approval for `facebook/blt-1b` & `facebook/blt-entropy`, upstream-compatible `bytelatent`/`xformers` runtime, and sufficient disk/VRAM/RAM headroom.
- **Stage C Supervised E1 Evaluation (`experiment_results.json`):** Ready on the annotation side (`data/annotation/researcher_annotated_pilot.jsonl` exists and is valid!), blocked solely on missing Stage A frozen BLT-1B representations (`extracted_representations.npz`).

### 6.3 Not Evaluated
- Full LC-HBLT training, Experiments A/C/D, independent multi-annotator adjudication, and statistical significance claims.

---

## 7. Limitations

1. **No real BLT-1B features extracted yet** due to gated HF auth (`HTTP 401`), upstream `bytelatent` `xformers` ABI pin, and `9.07 GB` checkpoint size vs. 4 GB RTX 3050 VRAM / 7.48 GiB RAM / 10.38 GiB free disk.
2. **Single-researcher pilot sample (`n = 24` records, `9` exact pairs across `5` scenarios):** Valid for bounded pilot probing once BLT-1B features exist, but insufficient for statistical significance or independent adjudication claims.

---

## 8. Hypothesis-Level Conclusions

- **H1 / H4:** Not tested in `E1`.
- **H2 / H3:** **Stage B researcher annotations provide concrete qualitative evidence of pragmatic-vs-propositional nuance** (3/12 pairs judged `partial` after authentic Indonesian pragmatic revisions; directness divergence observed on exact pairs such as `PAIR-003` and `PAIR-012`), **but model-level hypothesis testing remains unexecuted** pending Stage A BLT-1B feature extraction.

---

## 9. Overall Conclusion and Next Research Step

Stage B (researcher ground-truth import & validation) is **100% complete** (`9` exact alignment pairs + `3` partial pragmatic pairs imported cleanly with zero errors). Only Stage A (official BLT-1B checkpoint access & execution) stands between the current state and real `E1` C0/C1/C2 empirical numbers.

### Exact Next Steps to Unblock & Execute Stage A + Stage C
1. **Authenticate Hugging Face with approved access** to `https://huggingface.co/facebook/blt-1b` and `https://huggingface.co/facebook/blt-entropy`:
   ```bash
   /home/brian-hadian/.cache/polyweave_blt/.venv/bin/huggingface-cli login
   ```
2. **Ensure runtime & memory headroom** (either run on a cloud/external GPU host with $\ge 16$ GB VRAM, $\ge 25$ GB free disk, and upstream `facebookresearch/blt`'s Python 3.12 `uv.lock` environment, OR free $\ge 15$ GB additional disk locally and resolve `bytelatent/distributed.py`'s `xformers` op pin for CPU-offloaded inference).
3. **Run Stage A + Stage C on your already-imported annotations:**
   ```bash
   python3 scripts/run_blt1b_pilot.py --stage all --annotation-csv data/annotation/researcher_annotation_template.csv
   ```
