# PolyWeave — BLT-1B Experimental Pilot Report (`E1`)

**Experiment ID:** `E1 — Frozen BLT-1B Representational Separation Pilot`  
**Date:** `2026-12-13`  
**Backbone Specified:** Official Meta `facebook/blt-1b` + `facebook/blt-entropy` (`facebookresearch/blt`)  
**Current Execution Status:**
- **Hardware & Official BLT-1B Preflight:** **EXECUTED** (blocked on gated HF access, uninstalled `bytelatent`, and RTX 3050 / host RAM & disk constraints — see Section 3 & `inference_benchmark.json`).
- **Stage A (BLT-1B Inference & Feature Extraction):** **BLOCKED — NOT EXECUTED** (no substitute model used; zero fabricated inference metrics).
- **Stage B (Researcher Annotation Template, Guide, Importer & Pilot Eligibility Gate):** **IMPLEMENTED & TESTED** (`data/annotation/researcher_annotation_template.csv` ready; **awaiting researcher completion**).
- **Stage C (Supervised E1 C0 / C1 / C2 Evaluation):** **IMPLEMENTED & UNIT-TESTED ON SYNTHETIC FIXTURES; AWAITING REAL BLT-1B FEATURES & RESEARCHER ANNOTATIONS.**

---

## 1. Background and Research Motivation

PolyWeave investigates whether multilingual byte-level language modeling benefits from separating reusable low-level UTF-8 byte computation from language-conditioned linguistic interpretation and selectively shared higher-level representations. Prior work shows that the Byte Latent Transformer (BLT; Pagnoni et al., ACL 2025) eliminates subword tokenization through dynamic entropy-based byte patching, while recent 2026 multilingual pragmatics studies (Nasim et al., Findings of EMNLP 2026; Liu, Yang, & Wang, ACL 2026) highlight weak implicit pragmatic adaptation and cultural-distance transfer bottlenecks in multilingual language models.

Before training a full Language-Conditioned Hierarchical Byte Latent Transformer (LC-HBLT), a bounded experimental pilot over a **frozen pretrained BLT-1B** backbone provides a disciplined empirical probe of whether frozen byte-latent representations already preserve separable propositional and pragmatic signals across Indonesian (`id`) and English (`en`).

---

## 2. Purpose and Hypotheses Tested

This bounded pilot (`E1`) targets one focused research question:

> **Can a pretrained byte-level language model's representations preserve shared propositional content across Indonesian–English pairs while retaining language- and context-specific pragmatic information?**

`E1` probes the representational feasibility underlying **H2** (cross-lingual pragmatic divergence) and **H3** (selective propositional vs. pragmatic sharing) using lightweight downstream projection modules over frozen BLT-1B features. It does **not** test **H1** (entropy-patching stress tests), **H4** (hierarchical predictive training), or full LC-HBLT training.

---

## 3. BLT-1B Implementation and Hardware Configuration

Full preflight telemetry is recorded in [`environment.md`](environment.md) and [`inference_benchmark.json`](inference_benchmark.json).

- **Target Official Implementation:** `https://github.com/facebookresearch/blt` (`bytelatent`: `ByteLatentTransformer.from_pretrained("facebook/blt-1b")`, `LMTransformer.from_pretrained("facebook/blt-entropy")`, `BltTokenizerAndPatcher.from_pretrained("facebook/blt-1b")`).
- **Measured Host Hardware:** `12th Gen Intel(R) Core(TM) i5-12500H` (16 threads), `7.48 GiB` total RAM (`0.87–1.41 GiB` available, `6.23 GiB` free swap), `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,096 MiB` total / `3,621 MiB` free VRAM, Driver `595.99.02`, CUDA Driver `13.2`), and `8.8 GiB` non-root free disk (`df -h`) on `/`.
- **Measured Official Checkpoint Footprint (HF API):**
  - `facebook/blt-1b`: **`9.466 GB`** total (`model.safetensors`: **`9,067.81 MB`** due to large hash $n$-gram embedding tables + 1B transformer weights; `entropy_model`: `~199 MB`), **`gated: "manual"`** (`HTTP 401` unauthenticated).
  - `facebook/blt-entropy`: **`0.199 GB`**, **`gated: "manual"`**.
- **Exact Stage A Blocker:** Official inference could not run on this host because (1) no Hugging Face access token or local cache exists (`BLOCKED_HF_GATED_ACCESS_MISSING_AUTH`), (2) `bytelatent` / pinned `xformers` is not installed (`BLOCKED_BYTELATENT_NOT_INSTALLED`), and (3) `model.safetensors` (`9.07 GB`) exceeds both the RTX 3050's `3,621 MiB` free VRAM and the host's `7.48 GiB` physical RAM / `8.8 GiB` non-root free disk. In strict adherence to scientific integrity, **no substitute model was loaded and no inference metrics were fabricated.**

---

## 4. Dataset and Annotation Provenance

- **Original Seed Preserved Unchanged:** `data/seed/id_en_pragmatic_seed.jsonl` (`24` records, `12` `id`–`en` pairs across `6` scenarios; `SHA-256: f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`). All 24 seed records remain `native_review_status="synthetic_provisional"` (`0/24` ground-truth-eligible records, `0/12` eligible alignment pairs).
- **Researcher Annotation Materials Created:**
  - `data/annotation/researcher_annotation_template.csv` — 12 rows (1 row per `id`–`en` pair) with read-only seed anchors and all required PolyWeave schema fields (`pair_propositional_equivalence` including `uncertain`, acceptability, optional corrected text, speech-act preservation, naturalness 1–5, pragmatic appropriateness 1–5, directness, register, social relationship, confidence 1–5, optional marker spans JSON, notes).
  - `data/annotation/ANNOTATION_GUIDE.md` — Field definitions, allowed enums, and worked `exact` / `partial` / `non_equivalent` examples.
- **Strict Provenance Separation Implemented in Code:**
  - Completed researcher annotations import to a **separate** file (`data/annotation/researcher_annotated_pilot.jsonl`) as `native_review_status="human_reviewed_single"` (never `independently_adjudicated`), preserving original seed text in provenance metadata whenever revisions are supplied.
  - Canonical `get_eligible_alignment_pairs()` (`independently_adjudicated` + `verified_propositional_equivalent` + `exact`) remains **100% unchanged** and admits `0` single-researcher pairs.
  - Separate `get_researcher_pilot_alignment_pairs()` admits only complete `id`–`en` pairs with valid human annotations and `propositional_equivalence == "exact"`, while keeping `partial` and `non_equivalent` pairs in the pilot dataset for pragmatic analysis only.

---

## 5. Experimental Methods and Controls (`E1`)

Implemented in `src/polyweave/blt_pilot.py` and orchestrated via `scripts/run_blt1b_pilot.py`:

- **Primary Representation (Stage A):** Mean-pooled output of frozen `blt_model.global_transformer` (patch-level global representations directly aligned with PolyWeave's global communicative scope), with `blt_model.local_encoder` (byte-level) captured as a secondary diagnostic when accessible. Batch size `1`, `torch.inference_mode()`, all backbone parameters frozen (`requires_grad_(False)`).
- **Three Downstream Configurations (Stage C, matched total latent dimension `proj_dim`):**
  - **C0:** Shared linear projection (`proj_dim`) trained via symmetric InfoNCE on exact pilot pairs + common multi-class linear pragmatic head shared across `id` and `en`.
  - **C1:** Identical shared linear projection (`proj_dim`) + separate Indonesian and English linear pragmatic heads.
  - **C2:** Factorized representation — shared propositional projection (`proj_dim // 2`) trained via symmetric InfoNCE strictly on `get_researcher_pilot_alignment_pairs()`, paired with orthogonalized language-conditioned pragmatic projections (`proj_dim - proj_dim // 2`) for `id` and `en`.
- **Evaluations & Controls:**
  - *Primary:* Out-of-fold cross-lingual propositional retrieval (`Recall@1`, `Recall@5` when $n \ge 5$ else `not_evaluable`, `MRR`, positive vs. negative cosine similarity) + **shuffled-pair control**.
  - *Secondary:* Pragmatic preservation (`directness`, `register_verified`, `social_relationship_verified`) evaluated only when training folds have $\ge 2$ classes with $\ge 2$ examples per class (otherwise explicitly marked `not_evaluable`) + **shuffled-label control**.
  - *Validation:* Strict **Leave-One-Scenario-Out (LOSO)** CV grouped by `scenario_id` (zero scenario leakage verified on every fold), fixed random seed (`seed=42`), exact fold-level and sample-count logging.

---

## 6. Results

### 6.1 Actually Executed (Software-Integrity & Preflight)
1. **Preflight & Stage A Gate (`scripts/run_blt1b_pilot.py --stage extract`):** Executed cleanly; exited with code `2` and status `BLOCKED_CANNOT_LOAD_OFFICIAL_BLT1B` (`inference_benchmark.json`), documenting missing HF auth (`HTTP 401` on gated `facebook/blt-1b`), missing `bytelatent`, and RTX 3050 VRAM (`3,621 MiB` free) / host RAM (`7.48 GiB`) / disk (`8.8 GiB` free) mismatch against `facebook/blt-1b` (`9.466 GB`).
2. **Annotation Template Export (`scripts/export_researcher_annotations.py`):** Executed cleanly; wrote `12` pairs (`13` lines including header) to `data/annotation/researcher_annotation_template.csv`.
3. **Automated Test Suite (`pytest -v`, Python `3.13.18`, pytest `9.2.0`):** **35/35 passed** (`0` failed, `0` skipped, `1.91s`), including all 31 prior tests and 4 new tests in `tests/test_pilot_pipeline.py` verifying:
   - Export/import round-trip, revised-text provenance retention, and strict refusal to repair invalid enums/scores without reporting exact row errors;
   - Pilot eligibility separation (`get_researcher_pilot_alignment_pairs()` admits `exact` `human_reviewed_single` pairs while excluding `partial`/`non_equivalent` and leaving canonical `get_eligible_alignment_pairs()` strictly unchanged at `0`);
   - Refusal of Stage C to execute on synthetic provisional records (`AWAITING_RESEARCHER_ANNOTATIONS`);
   - Deterministic LOSO execution of C0, C1, C2 and shuffled controls on an in-memory synthetic unit-test matrix (software check only — no synthetic results persisted).
4. **Provisional Seed Integrity (`python3 scripts/validate_dataset.py --check-splits`):** Passed (`0` errors, `1` provisional warning; seed SHA-256 unchanged).

### 6.2 Blocked (Not Executed)
- **BLT-1B Inference Latency, Peak VRAM, Byte NLL, Patch & Entropy Statistics, and Extracted Features (`extracted_representations.npz`):** Not executed due to gated HF access, uninstalled `bytelatent`/`xformers`, and host VRAM/RAM/disk limits.

### 6.3 Awaiting Researcher Annotation (Not Executed)
- **`annotation_validation.json` & `data/annotation/researcher_annotated_pilot.jsonl`:** Awaiting completion of `data/annotation/researcher_annotation_template.csv` by the researcher.
- **`experiment_results.json` (E1 C0 / C1 / C2 Retrieval & Pragmatic Preservation):** Not executed (requires both Stage A frozen BLT-1B features and Stage B researcher annotations).

### 6.4 Not Evaluated in This Pilot
- Full LC-HBLT training, Experiments A/C/D, multi-annotator independent adjudication, statistical significance claims, and languages beyond Indonesian and English.

---

## 7. Limitations

1. **No empirical model results yet:** Neither BLT-1B inference nor supervised C0/C1/C2 comparison has run on real model features or real human labels.
2. **Hardware mismatch for official BLT-1B:** `facebook/blt-1b/model.safetensors` is `9.07 GB` (owing to hash $n$-gram tables), making full-GPU inference infeasible on a 4 GB RTX 3050 Laptop GPU and unsafe for CPU loading on a 7.5 GB RAM / 8.8 GB free-disk host.
3. **Single-researcher pilot scope:** Once annotated, `human_reviewed_single` labels represent bounded pilot reference labels—not independently adjudicated ground truth—and `n = 12` pairs across `6` scenarios cannot support statistical significance or general multilingual claims.

---

## 8. Hypothesis-Level Conclusions

- **H1 (Predictability–abstraction mismatch):** Not tested in `E1`.
- **H2 (Pragmatic divergence) & H3 (Selective representation sharing):** **Inconclusive / Unevaluated** — pipeline and controls are implemented and verified in unit tests, but empirical evaluation awaits real BLT-1B feature extraction (Stage A) and researcher annotation (Stage B).
- **H4 (Hierarchical predictive advantage):** Not tested in `E1` (frozen BLT-1B backbone has no hierarchical predictive training).

---

## 9. Overall Conclusion and Next Research Step

The repository now contains a complete, fail-closed, CPU-tested experimental pipeline (`E1`) connecting official Meta BLT-1B extraction (`Stage A`), strict single-researcher annotation import with provenance preservation (`Stage B`), and LOSO C0/C1/C2 evaluation with shuffled controls (`Stage C`), without weakening the canonical independently adjudicated eligibility gate or fabricating results.

### Concrete Next Steps to Execute E1 End-to-End
1. **Complete Researcher Annotation:** Fill in all 12 rows of `data/annotation/researcher_annotation_template.csv` following `data/annotation/ANNOTATION_GUIDE.md`.
2. **Unblock Official BLT-1B Access & Compute:** Obtain Hugging Face access approval for `facebook/blt-1b` and `facebook/blt-entropy`, authenticate via `huggingface-cli login`, and install `facebookresearch/blt` (`bytelatent`) in an isolated environment on a host with $\ge 25$ GB free disk and $\ge 16$ GB VRAM (or $\ge 16$ GB RAM with CPU-offloaded hash embeddings).
3. **Run the Full Pilot Command:**
   ```bash
   python3 scripts/run_blt1b_pilot.py --stage all --annotation-csv data/annotation/researcher_annotation_template.csv
   ```
