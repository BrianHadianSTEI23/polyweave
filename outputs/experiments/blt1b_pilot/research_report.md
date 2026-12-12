# PolyWeave — BLT-1B Experimental Pilot Report (`E1`)

**Experiment ID:** `E1 — Frozen BLT-1B Representational Separation Pilot`  
**Updated:** `2026-12-13` *(Post E1 Evaluation-Correctness Correction; see [`evaluation_correction.md`](evaluation_correction.md))*  
**Backbone Executed:** Official Meta `facebook/blt-1b` + `facebook/blt-entropy` (`facebookresearch/blt`, frozen `torch.bfloat16` inference on external Colab `NVIDIA A100-SXM4-40GB`)  
**Current Execution Status:**
- **Stage A (External Colab A100 Frozen BLT-1B Inference & Feature Extraction):** **EXECUTED & PRESERVED** (`24/24` records succeeded on `NVIDIA A100-SXM4-40GB`; peak VRAM **`26,441.55 MiB` allocated** / **`26,524.00 MiB` reserved**; steady-state latency **`74.91 ± 3.34 ms`**; `0` NaNs/Infs in `extracted_representations.npz`; **no model substitution**). **Does not establish local RTX 3050 compatibility.**
- **Stage B (Single-Researcher Annotation Validation & Import):** **EXECUTED & PRESERVED** (`12/12` pairs / `24/24` records imported with `0` errors to `data/annotation/researcher_annotated_pilot.jsonl`; **`9` exact pairs** admitted to `E1` pilot alignment, **`3` partial pairs** retained for pragmatic analysis only; canonical independently adjudicated count remains **`0`**).
- **Stage C (Corrected Local CPU Evaluation on Saved Representations):** **EXECUTED & PASSED** after fixing (1) the omitted L2-normalization Jacobian in the InfoNCE gradient and (2) cross-fold projection mixing in out-of-fold LOSO retrieval. Re-executed on local workstation CPU (`12th Gen Intel(R) Core(TM) i5-12500H`) using the saved `extracted_representations.npz` without reloading BLT-1B; results saved to `experiment_results.json`.
- **Not Evaluated:** Full LC-HBLT training, Experiments A/C/D, independent multi-annotator adjudication, secondary `local_encoder` probing, and statistical significance testing.

> **Audit Note on Superseded Results:** An earlier revision (`a0a70ad`) reported inflated retrieval metrics (`Recall@1 = 0.7778–0.8889`, shuffled control `0.4444–0.5556`) caused by mixing embeddings transformed by different fold-specific projection matrices and omitting the L2-normalization Jacobian from the InfoNCE gradient. Those earlier retrieval numbers are **invalidated and superseded** by the corrected results below (see [`evaluation_correction.md`](evaluation_correction.md)).

---

## 1. Background and Research Motivation

PolyWeave investigates whether multilingual byte-level language modeling benefits from separating reusable low-level UTF-8 byte computation from language-conditioned linguistic interpretation and selectively shared higher-level representations. The Byte Latent Transformer (BLT; Pagnoni et al., ACL 2025) replaces fixed subword tokenization with entropy-based dynamic byte patching, while recent 2026 empirical studies (Nasim et al., Findings of EMNLP 2026; Liu, Yang, & Wang, ACL 2026) document implicit pragmatic adaptation deficits and cultural-distance bottlenecks in cross-lingual transfer.

Experiment `E1` is a bounded experimental pilot probing whether a **frozen pretrained official Meta BLT-1B** backbone preserves separable cross-lingual propositional content and language-/context-specific pragmatic information across Indonesian (`id`) and English (`en`), without training or fine-tuning the backbone or claiming full LC-HBLT validation.

---

## 2. Purpose and Hypotheses Tested

Primary question for `E1`:

> **Can a pretrained byte-level language model's representations preserve shared propositional content across Indonesian–English pairs while retaining language- and context-specific pragmatic information?**

`E1` probes the representational feasibility underlying **H2** (pragmatic divergence) and **H3** (selective representation sharing) using frozen BLT-1B representations and lightweight downstream linear projections/heads. It does **not** implement LC-HBLT and does **not** formally test **H1** or **H4** (though Stage A's dynamic patching telemetry produces an observational diagnostic relevant to **H1**).

---

## 3. BLT-1B Implementation and Hardware Provenance

Full hardware, software, and SHA-256 provenance details are recorded in [`environment.md`](environment.md) and [`inference_benchmark.json`](inference_benchmark.json).

- **Official Checkpoints:** `facebook/blt-1b` (`dim_global=2048`, `25` layers; `dim_local_encoder=1024`, `1` layer; `dim_local_decoder=1024`, `9` layers; 6 hash n-gram tables `n=3..8`, `vocab=500,002`; `patching_mode="entropy"`, `threshold=1.335442066192627`) paired with `facebook/blt-entropy` (`dim=768`, `14` layers).
- **Stage A Hardware (External Colab Pro A100):** Executed on **`NVIDIA A100-SXM4-40GB`** (`39.49 GiB` VRAM, Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`), `torch.bfloat16`, batch size `1`, `torch.inference_mode()`, all BLT-1B parameters frozen. Measured peak GPU memory was **`26,441.55 MiB` allocated** (`26,524.00 MiB` reserved; ~`25.82 GiB`).
  - Self-attention used PyTorch `sdpa` (`BLT_SUPPRESS_ATTN_ERROR=1`, equivalent to causal `block_causal`/`local_block_causal` for single short utterances `< 512` bytes containing no internal EOS boundaries), while cross-attention preserved official `cross_attn_use_flex_attention=True` (`BlockMask`) via native PyTorch `torch.compile(flex_attention, dynamic=True)`.
- **Local Workstation Hardware vs. Intended Target:**
  - *Intended target in pilot spec:* `Intel Core Ultra 7` + `NVIDIA RTX 3050 Laptop GPU` (`4 GB` VRAM).
  - *Actual measured local workstation (`lscpu` / `nvidia-smi`):* **`12th Gen Intel(R) Core(TM) i5-12500H`** (`16` logical CPUs), `7.48 GiB` RAM, `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,096 MiB` total / `3,621 MiB` free VRAM).
  - **Explicit Hardware Caveat:** Because official `facebook/blt-1b` required `26,441.55 MiB` peak allocated VRAM on the external A100, **the Colab A100 run does NOT establish RTX 3050 compatibility**.
- **Stage C Hardware (Local CPU Re-execution):** Executed locally on the `i5-12500H` CPU using the saved `extracted_representations.npz` (`SHA-256: 753cb7d5...`); BLT-1B was not reloaded.
- **Representation Selection:**
  - **Primary representation (used in Stage C):** Mean-pooled `blt_model.global_transformer` patch states (`shape = (24, 2048)`, `float32`, `0` NaN/Inf, mean L2 norm `66.99`), selected because global patch representations aggregate cross-patch utterance context corresponding to LC-HBLT Level-2 communicative scope.
  - **Secondary diagnostic (saved in `extracted_representations.npz`, not yet probed in Stage C):** Mean-pooled `blt_model.local_encoder` byte states (`shape = (24, 1024)`, `float32`, `0` NaN/Inf, mean L2 norm `1.01`).

---

## 4. Dataset and Annotation Provenance (Stage B Preserved Unchanged)

- **Original Synthetic Seed Preserved Unchanged:** `data/seed/id_en_pragmatic_seed.jsonl` (`SHA-256: f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`; all `24` records remain `synthetic_provisional`).
- **Researcher-Annotated Pilot Dataset (`data/annotation/researcher_annotated_pilot.jsonl`):**
  - `SHA-256: 2e093a2c5315db66c26bfc0ba3c6058d6255058952f932b6dcf3b6db6656a875`; imported from `data/annotation/researcher_annotation_template.csv` with **`0` row errors and `0` global errors** (`annotation_validation.json`).
  - `24` records (`12 id`, `12 en`), `12` pairs across `6` scenarios (`SCN-001`..`SCN-006`).
  - All `24` records carry `native_review_status = "human_reviewed_single"` (single-researcher pilot reference labels, **not** independently adjudicated ground truth).
  - **Pilot Alignment Gate (`get_researcher_pilot_alignment_pairs()`):** Admits **`9` `exact` pairs** (`PAIR-001`, `PAIR-003`, `PAIR-004`, `PAIR-005`, `PAIR-006`, `PAIR-007`, `PAIR-008`, `PAIR-011`, `PAIR-012` across `5` scenarios; `SCN-005` has `0` exact pairs). Excludes **`3` `partial` pairs** (`PAIR-002`, `PAIR-009`, `PAIR-010`) from exact propositional alignment while retaining them for pragmatic evaluation.
  - **Researcher Text Revisions Preserved With Provenance (`5` records):** `PAIR-002` (EN), `PAIR-004` (EN), `PAIR-007` (ID), `PAIR-009` (ID), `PAIR-010` (ID); original seed strings preserved in `original_seed_text` notes; `59` verified UTF-8 marker spans.
  - **Canonical Independently Adjudicated Gate Unchanged:** `get_eligible_alignment_pairs()` returns **`0/12`** pairs on both the seed and researcher-annotated files.

---

## 5. Experimental Methods, Fixed Parameters, and Controls (`E1` Stage C)

Implemented in `src/polyweave/blt_pilot.py` and executed on local CPU over the saved frozen `global_transformer` 2048-d representations:

### Fixed Experimental Parameters (Untuned)
- **Validation:** Leave-One-Scenario-Out (`LOSO`) cross-validation over the `6` scenarios (`20` train / `4` val records per fold; zero scenario, pair, or proposition leakage asserted per fold).
- **Random seed:** `42`
- **Total latent projection dimension:** `32`
- **Alignment projection (`W_prop`):** Symmetric InfoNCE with exact L2-normalization Jacobian (`steps = 120`, `lr = 0.05`, `temperature = 0.2`, `l2_reg = 0.01`).
- **Pragmatic linear heads (Ridge classifier):** Closed-form multi-class Ridge regression (`l2_reg = 1.0`).
- **Retrieval candidate bank:** Fixed bank of all **`9` exact-pair English representations**. For every held-out Indonesian query in fold $f$, **both the query and all `9` English candidates are transformed using that single fold's projection matrix $W^{(f)}$** before computing cosine similarities and ranks (never mixing embeddings across different fold projection spaces).

| Config | Representation & Head Structure | Total Latent Dim |
| :--- | :--- | :---: |
| **C0** | Shared `32`-d linear propositional projection (`W_prop`, symmetric InfoNCE on training exact pairs) + single pooled Ridge pragmatic classifier across Indonesian and English | `32` |
| **C1** | Same shared `32`-d projection (`W_prop`) + separate Indonesian and English Ridge pragmatic classifiers | `32` |
| **C2** | Factorized representation: `16`-d shared propositional projection (`W_prop`) + `16`-d per-language SVD pragmatic projections (`W_prag,id`, `W_prag,en`) orthogonalized against `W_prop` + separate Indonesian and English pragmatic classifiers | `32` (`16 + 16`) |

- **Controls:** Shuffled-pair control (fitting `W_prop_shuf` on deterministically permuted English training targets within each fold, evaluated against the same fixed 9-candidate English bank transformed by `W_prop_shuf`) and shuffled-label control for every pragmatic attribute per fold.

---

## 6. Results

### 6.1 Stage A — Executed Official Frozen BLT-1B Inference & Dynamic Patching Telemetry (External Colab A100)

All `24/24` utterances succeeded (`model_load_seconds = 36.657 s`; peak VRAM `26,441.55 MiB` allocated / `26,524.00 MiB` reserved; exact `record_ids` alignment verified; `0` NaN/Inf). First `3` records incurred `torch.compile(flex_attention, dynamic=True)` JIT compilation (`8,050.85 ms`, `13,210.94 ms`, `11,246.03 ms`); steady-state inference across `REC-004`..`REC-024` (`n = 21`) averaged **`74.91 ± 3.34 ms`** (`min 71.17 ms`, `max 85.86 ms`; overall median `74.53 ms`).

| Language | Records (`n`) | Mean UTF-8 Bytes (min–max) | Mean Byte NLL in nats (std) | Mean Entropy (`blt-entropy`) | Mean Patch Count (min–max) | Mean Patch Length in bytes (min–max) | Aggregate Bytes / Patch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Indonesian (`id`)** | `12` | `112.92` (`77–162`) | `1.2398` (`±0.2714`) | `1.7417` (`1.4463–2.0936`) | **`73.75`** (`49–87`) | **`1.562`** (`1.234–2.000`) | `1.531` |
| **English (`en`)** | `12` | `101.50` (`71–136`) | `0.8037` (`±0.1526`) | `0.8825` (`0.5927–1.1341`) | **`28.42`** (`16–39`) | **`3.777`** (`2.714–5.688`) | `3.572` |

**Stage A Observation (Entropy & Patching Asymmetry):** On communicative pairs of comparable UTF-8 byte length (`112.9` vs. `101.5` bytes), official `facebook/blt-entropy` assigns nearly **2× higher mean byte entropy** to Indonesian (`1.7417` vs. `0.8825`), triggering **2.60× more dynamic patches** (`73.75` vs. `28.42`) under the shared global threshold (`1.3354`). Indonesian text is segmented to **`1.56` bytes/patch** whereas English averages **`3.78` bytes/patch**, and Indonesian incurs higher byte NLL (`1.240` vs. `0.804` nats/byte, i.e., `1.789` vs. `1.160` bits/byte).

### 6.2 Stage C — Corrected Representational Separation Pilot (`E1`: C0 vs. C1 vs. C2, LOSO CV on Local CPU)

Source: `outputs/experiments/blt1b_pilot/experiment_results.json` (`n = 24` human-reviewed pilot records, `6` scenarios, `9` exact alignment pairs, fixed `9`-candidate English bank, `proj_dim = 32`, `seed = 42`).

#### Primary Evaluation: Cross-Lingual Propositional Retrieval (Fold-Consistent Projection, `n = 9` Queries Against Fixed 9-Candidate English Bank)

| Config | Latent Dim | Recall@1 (`n=9`) | Recall@5 (`n=9`) | MRR (`n=9`) | Mean Pos / Neg Cosine | Shuffled-Pair Control R@1 / R@5 / MRR | Shuffled Control Pos / Neg Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** (Shared `32d` + pooled head) | `32` | `0.1111` (`1/9`) | `1.0000` | `0.4537` | `+0.4947` / `+0.0122` | `0.0000` / `0.7778` / `0.3519` | `+0.2795` / `+0.0077` |
| **C1** (Shared `32d` + ID/EN heads) | `32` | `0.1111` (`1/9`) | `1.0000` | `0.4537` | `+0.4947` / `+0.0122` | `0.0000` / `0.7778` / `0.2759` | `+0.0549` / `+0.0003` |
| **C2** (Factorized `16d+16d`) | `32` | **`0.3333`** (`3/9`) | `1.0000` | **`0.5537`** | `+0.5245` / `+0.0106` | `0.1111` / `0.8889` / `0.3407` | `+0.1962` / `-0.0145` |

*Per-Query Ranks Across Held-Out Folds (Candidate Bank Size = 9):*
- **`C0` & `C1` (identical `32d` `W_prop`):** `PAIR-001: 1`, `PAIR-003: 3`, `PAIR-004: 2`, `PAIR-005: 3`, `PAIR-006: 2`, `PAIR-007: 4`, `PAIR-008: 3`, `PAIR-011: 2`, `PAIR-012: 3` (`1/9` at rank 1; all `9/9` in top 4).
- **`C2` (`16d` `W_prop`):** `PAIR-001: 2`, `PAIR-003: 5`, `PAIR-004: 1`, `PAIR-005: 4`, `PAIR-006: 1`, `PAIR-007: 5`, `PAIR-008: 3`, `PAIR-011: 2`, `PAIR-012: 1` (`3/9` at rank 1; all `9/9` in top 5).
- **Control Sanity Check:** With fold-consistent projection restored, shuffled-pair control `Recall@1` is `0.0000–0.1111` (aligned with uniform chance `1/9 = 0.1111`). Real-pair alignment outperforms its shuffled-pair control in `MRR` and `mean_pos_cosine` across all three configurations (`+0.10` to `+0.21` MRR; `+0.22` to `+0.44` mean positive cosine), though absolute `Recall@1` remains low (`1/9` for `C0`/`C1`; `3/9` for `C2`) under severe `p >> n` training scarcity (`2048`-d inputs, `7–8` training pairs per fold).

#### Secondary Evaluation: Pragmatic Information Preservation (Out-of-Fold LOSO, `n = 24`)

| Config | `directness` Acc [`Shuffled Ctrl`] | `register_verified` Acc [`Shuffled Ctrl`] | `social_relationship_verified` Acc [`Shuffled Ctrl`] |
| :--- | :---: | :---: | :---: |
| **C0** (Shared `32d` + pooled head) | `0.7500` [`0.3750`] | **`0.6667`** [`0.4583`] | **`0.7500`** [`0.4167`] |
| **C1** (Shared `32d` + ID/EN heads) | **`0.8333`** [`0.5000`] | `0.5417` [`0.4167`] | `0.6667` [`0.3333`] |
| **C2** (Factorized `16d+16d` + ID/EN heads) | `0.7083` [`0.4583`] | **`0.6667`** [`0.5000`] | **`0.7500`** [`0.4167`] |

#### Fold-Level LOSO Breakdown (`n_val = 4` Records per Held-Out Scenario)

| Held-Out Scenario | Exact Val Pairs | `C0` (Dir / Reg / Soc) | `C1` (Dir / Reg / Soc) | `C2` (Dir / Reg / Soc) |
| :--- | :---: | :---: | :---: | :---: |
| `SCN-001` | `1` | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` |
| `SCN-002` | `2` | `0.50 / 0.50 / 1.00` | `0.50 / 0.50 / 1.00` | `0.50 / 0.50 / 1.00` |
| `SCN-003` | `2` | `1.00 / 0.75 / 0.50` | `1.00 / 0.75 / 0.50` | `1.00 / 1.00 / 0.50` |
| `SCN-004` | `2` | `0.75 / 0.75 / 0.75` | `1.00 / 0.25 / 0.50` | `0.75 / 0.50 / 0.75` |
| `SCN-005` | `0` *(both pairs partial)* | `0.50 / 0.25 / 0.50` | `0.75 / 0.25 / 0.50` | `0.75 / 0.50 / 0.50` |
| `SCN-006` | `2` | `0.75 / 0.75 / 0.75` | `0.75 / 0.50 / 0.50` | `0.25 / 0.50 / 0.75` |

### 6.3 Not Evaluated
- Full LC-HBLT architecture or trainable local adapters, Experiments A/C/D, causal activation patching, secondary `local_encoder` probing, independent multi-annotator adjudication, and statistical significance testing.

---

## 7. Limitations

1. **Very Small Pilot Sample (`n = 24` records, `9` exact pairs across `5` scenarios):** A single utterance shifts fold pragmatic accuracy by `25` percentage points (`n_val = 4`) and overall pragmatic accuracy by `4.2` percentage points; a single query shifts retrieval `Recall@1` by `11.1` percentage points (`1/9`). **No statistical significance or general multilingual conclusions can be drawn.**
2. **Severe High-Dimensional Low-Sample Regime (`d = 2048`, `7–8` exact training pairs per fold):** Fitting a `2048 × 32` (`C0`/`C1`) or `2048 × 16` (`C2`) linear alignment matrix on `7–8` training pairs leaves `Recall@1` weak (`0.1111`–`0.3333`) even though positive cosine similarity (`+0.49`–`+0.52`) substantially exceeds negative cosine similarity (`+0.01`). The `2`-query advantage of `C2` (`3/9` vs `1/9`) may reflect lower dimensionality (`16` vs `32`) reducing overfitting rather than a validated factorization benefit.
3. **Single-Researcher Pilot Labels (`human_reviewed_single`):** Labels are single-researcher working reference annotations, not independently adjudicated ground truth (`canonical_independently_adjudicated_pairs = 0`).
4. **External A100 Inference Does Not Establish Local RTX 3050 Feasibility:** Stage A required `26,441.55 MiB` VRAM on Colab A100; local host inference on the `4,096 MiB` RTX 3050 (`i5-12500H`, `7.48 GiB` RAM) remains infeasible without further model offloading/quantization work.
5. **Frozen Post-Hoc Linear Probing vs. End-to-End LC-HBLT:** `E1` probes frozen `global_transformer` mean-pooled patch vectors; it cannot address upstream Indonesian over-segmentation (`1.56` bytes/patch) or learn language-conditioned local encoders.
6. **Self-Attention Backend Qualification:** Stage A ran with PyTorch `sdpa` rather than custom `xformers` block-causal kernels; while equivalent for single short utterances `< 512` bytes without internal EOS markers, multi-document packed sequences would require block-diagonal masks.

---

## 8. Hypothesis-Level Conclusions

- **H1 (Predictability–abstraction mismatch) — Not formally tested in `E1`, but observationally motivated by Stage A:** Official `facebook/blt-entropy` fragmented Indonesian into `1.56` bytes/patch (`73.75` patches/utterance) vs. `3.78` bytes/patch (`28.42` patches/utterance) for length-matched English utterances.
- **H2 (Pragmatic divergence) & H3 (Selective representation sharing) — Inconclusive at `n = 24` (neither confirmed nor refuted):**
  - After correcting both evaluation bugs, all three configurations beat their shuffled-pair controls on retrieval `MRR` and positive cosine similarity (`+0.49`–`+0.52` vs `+0.05`–`+0.28` shuffled) and beat their shuffled-label controls on all three pragmatic attributes (`directness`, `register_verified`, `social_relationship_verified`).
  - However, **exact top-1 cross-lingual retrieval from frozen BLT-1B representations is weak under `7–8` training pairs** (`C0`/`C1`: `1/9 = 0.1111`, `MRR = 0.4537`; `C2`: `3/9 = 0.3333`, `MRR = 0.5537`), and pragmatic results are **mixed across configurations** (`C1` highest on `directness` at `0.8333`; `C0` and `C2` tied on `register_verified` at `0.6667` and `social_relationship_verified` at `0.7500`).
  - Given `n = 24` records (`9` exact pairs) and `human_reviewed_single` labels, these modest differences do **not** validate `C2` over `C0`/`C1` and cannot confirm or refute **H2** or **H3**.
- **H4 (Hierarchical predictive advantage) — Not tested in `E1`.**

---

## 9. Overall Conclusion and Next Research Step

With both evaluation bugs corrected and regression-tested, Experiment `E1` establishes a verified end-to-end measurement pipeline over official frozen Meta `facebook/blt-1b` + `facebook/blt-entropy` features (`n = 24` Indonesian–English pilot utterances). The corrected pilot demonstrates:
1. **Substantial cross-lingual dynamic patching asymmetry** in official BLT-1B (`1.56` bytes/patch in Indonesian vs. `3.78` bytes/patch in English).
2. **Above-control pragmatic decodability (`0.54`–`0.83`) and positive cross-lingual alignment signal (`MRR = 0.45–0.55`, `Recall@5 = 1.00`)**, paired with **low top-1 retrieval (`Recall@1 = 0.11–0.33`)** and **inconclusive differences across `C0`, `C1`, and `C2`** at `n = 24`.

### Recommended Next Research Steps
1. **Expand the Indonesian–English pragmatic corpus** ($\ge 150\text{–}300$ pairs across $\ge 25$ scenarios) and obtain **independent multi-annotator adjudication** to unlock `get_eligible_alignment_pairs()`.
2. **Execute Experiment A (Entropy & Patch-Boundary Stress Testing)** on Indonesian vs. English utterances to investigate whether the observed `1.56` bytes/patch fragmentation affects morphological and pragmatic boundary alignment.
3. **Move beyond frozen post-hoc linear projections** to parameter-matched language-conditioned local adapters (Experiment C) once an independently adjudicated corpus is available.
