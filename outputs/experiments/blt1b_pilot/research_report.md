# PolyWeave — BLT-1B Experimental Pilot Report (`E1`)

**Experiment ID:** `E1 — Frozen BLT-1B Representational Separation Pilot`  
**Updated:** `2026-12-13`  
**Backbone Executed:** Official Meta `facebook/blt-1b` + `facebook/blt-entropy` (`facebookresearch/blt`, frozen `torch.bfloat16` inference on `NVIDIA A100-SXM4-40GB`)  
**Current Execution Status:**
- **Stage A (Official Frozen BLT-1B Inference & Feature Extraction):** **EXECUTED & PASSED** (`24/24` records succeeded on `NVIDIA A100-SXM4-40GB`; peak VRAM **`26,441.55 MiB` allocated** / **`26,524.00 MiB` reserved**; steady-state latency **`74.91 ± 3.34 ms`**; `0` NaNs/Infs in `extracted_representations.npz`; **no model substitution**).
- **Stage B (Researcher Annotation Validation & Import):** **EXECUTED & PASSED** (`12/12` pairs / `24/24` records imported with `0` errors to `data/annotation/researcher_annotated_pilot.jsonl`; **`9` exact pairs** admitted to `E1` pilot alignment, **`3` partial pairs** retained for pragmatic analysis only; canonical independently adjudicated count remains **`0`**).
- **Stage C (Supervised E1 C0 / C1 / C2 Evaluation):** **EXECUTED & PASSED** (Leave-One-Scenario-Out CV across all `6` scenarios on frozen BLT-1B `global_transformer` representations, `proj_dim=32`, `seed=42`, with shuffled-pair and shuffled-label controls; saved to `experiment_results.json`; all real C0/C1/C2 retrieval and pragmatic metrics independently reproduced on local CPU).
- **Not Evaluated:** Full LC-HBLT training, Experiments A/C/D, independent multi-annotator adjudication, and statistical significance testing.

---

## 1. Background and Research Motivation

PolyWeave investigates whether multilingual byte-level language modeling benefits from separating reusable low-level UTF-8 byte computation from language-conditioned linguistic interpretation and selectively shared higher-level representations. The Byte Latent Transformer (BLT; Pagnoni et al., ACL 2025) replaces fixed subword tokenization with entropy-based dynamic byte patching, while recent 2026 empirical studies (Nasim et al., Findings of EMNLP 2026; Liu, Yang, & Wang, ACL 2026) document implicit pragmatic adaptation deficits and cultural-distance bottlenecks in cross-lingual transfer.

Experiment `E1` is a bounded experimental pilot probing whether a **frozen pretrained official Meta BLT-1B** backbone preserves separable cross-lingual propositional content and language-/context-specific pragmatic information across Indonesian (`id`) and English (`en`), without training or fine-tuning the backbone or claiming full LC-HBLT validation.

---

## 2. Purpose and Hypotheses Tested

Primary question for `E1`:

> **Can a pretrained byte-level language model's representations preserve shared propositional content across Indonesian–English pairs while retaining language- and context-specific pragmatic information?**

`E1` probes the representational feasibility underlying **H2** (pragmatic divergence) and **H3** (selective representation sharing) using frozen BLT-1B representations and lightweight downstream linear projections/heads. It does **not** implement LC-HBLT and does **not** formally test **H1** or **H4** (though Stage A's dynamic patching telemetry produces an important observational diagnostic relevant to **H1**).

---

## 3. BLT-1B Implementation and Hardware Configuration

Full hardware, software, and SHA-256 provenance details are recorded in [`environment.md`](environment.md) and [`inference_benchmark.json`](inference_benchmark.json).

- **Official Checkpoints:** `facebook/blt-1b` (`dim_global=2048`, `25` layers; `dim_local_encoder=1024`, `1` layer; `dim_local_decoder=1024`, `9` layers; 6 hash n-gram tables `n=3..8`, `vocab=500,002`; `patching_mode="entropy"`, `threshold=1.335442066192627`) paired with `facebook/blt-entropy` (`dim=768`, `14` layers).
- **Hardware Placement & Why Colab A100 Was Used:**
  - Local preflight (`NVIDIA GeForce RTX 3050 Laptop GPU`, `4,096 MiB` total / `3,621 MiB` free VRAM, `7.48 GiB` RAM, `10.38 GiB` free disk) could not host the `9.67 GB` combined checkpoints.
  - Stage A was executed via VS Code connected to Google Colab Pro on **`NVIDIA A100-SXM4-40GB`** (`39.49 GiB` VRAM, Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`), using `torch.bfloat16`, batch size `1`, and `torch.inference_mode()` with all BLT-1B weights frozen (`requires_grad=False`).
  - Measured peak GPU memory was **`26,441.55 MiB` allocated** (`26,524.00 MiB` reserved), confirming quantitatively why local 4 GB VRAM execution was impossible.
  - Self-attention used PyTorch `sdpa` (`BLT_SUPPRESS_ATTN_ERROR=1`, equivalent to causal `block_causal`/`local_block_causal` for single short utterances `< 512` bytes containing no internal EOS boundaries), while cross-attention preserved official `cross_attn_use_flex_attention=True` (`BlockMask`) via native PyTorch `torch.compile(flex_attention, dynamic=True)`.
- **Representation Selection:**
  - **Primary representation (used in Stage C):** Mean-pooled `blt_model.global_transformer` patch states (`shape = (24, 2048)`, `float32`, `0` NaN/Inf, mean L2 norm `66.99`), selected because global patch representations aggregate cross-patch utterance context corresponding to LC-HBLT Level-2 communicative scope.
  - **Secondary diagnostic (saved in `extracted_representations.npz`):** Mean-pooled `blt_model.local_encoder` byte states (`shape = (24, 1024)`, `float32`, `0` NaN/Inf, mean L2 norm `1.01`).

---

## 4. Dataset and Annotation Provenance (Stage B Executed)

- **Original Synthetic Seed Preserved Unchanged:** `data/seed/id_en_pragmatic_seed.jsonl` (`SHA-256: f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`; all `24` records remain `synthetic_provisional`).
- **Researcher-Annotated Pilot Dataset (`data/annotation/researcher_annotated_pilot.jsonl`):**
  - Imported from `data/annotation/researcher_annotation_template.csv` with **`0` row errors and `0` global errors** (`annotation_validation.json`).
  - `24` records (`12 id`, `12 en`), `12` pairs across `6` scenarios (`SCN-001`..`SCN-006`).
  - All `24` records carry `native_review_status = "human_reviewed_single"` (single-researcher pilot reference labels, **not** independently adjudicated ground truth).
  - **Pilot Alignment Gate (`get_researcher_pilot_alignment_pairs()`):** Admits **`9` `exact` pairs** (`PAIR-001`, `PAIR-003`, `PAIR-004`, `PAIR-005`, `PAIR-006`, `PAIR-007`, `PAIR-008`, `PAIR-011`, `PAIR-012` across `5` scenarios; `SCN-005` has `0` exact pairs). Excludes **`3` `partial` pairs** (`PAIR-002`, `PAIR-009`, `PAIR-010`) from exact propositional alignment while retaining them for pragmatic evaluation.
  - **Researcher Text Revisions Preserved With Provenance (`5` records):** `PAIR-002` (EN), `PAIR-004` (EN), `PAIR-007` (ID), `PAIR-009` (ID), `PAIR-010` (ID); original seed strings preserved in `original_seed_text` notes; `59` verified UTF-8 marker spans.
  - **Canonical Independently Adjudicated Gate Unchanged:** `get_eligible_alignment_pairs()` returns **`0/12`** pairs on both the seed and researcher-annotated files.

---

## 5. Experimental Methods and Controls (`E1` Stage C)

Implemented in `src/polyweave/blt_pilot.py` and executed with `--proj-dim 32 --seed 42` (`l2_reg = 1.0`, frozen `global_transformer` 2048-d inputs):

| Config | Representation & Head Structure | Total Latent Dim |
| :--- | :--- | :---: |
| **C0** | Shared `32`-d linear propositional projection (`W_prop`, symmetric InfoNCE on training exact pairs) + single pooled Ridge pragmatic classifier across Indonesian and English | `32` |
| **C1** | Same shared `32`-d projection (`W_prop`) + separate Indonesian and English Ridge pragmatic classifiers | `32` |
| **C2** | Factorized representation: `16`-d shared propositional projection (`W_prop`) + `16`-d per-language SVD pragmatic projections (`W_prag,id`, `W_prag,en`) orthogonalized against `W_prop` + separate Indonesian and English pragmatic classifiers | `32` (`16 + 16`) |

- **Validation Protocol:** Strict Leave-One-Scenario-Out (`LOSO`) cross-validation over the `6` scenarios (`20` train / `4` val records per fold; zero scenario, pair, or proposition leakage asserted in every fold).
- **Primary Evaluation (Propositional Retrieval):** Out-of-fold Indonesian → English retrieval across all `9` pilot exact pairs (`Recall@1`, `Recall@5`, `MRR`, mean positive vs. negative cosine similarity), paired with a **shuffled-pair control** (training `W_prop` on permuted English targets within each fold).
- **Secondary Evaluation (Pragmatic Preservation):** Out-of-fold classification accuracy on `directness`, `register_verified`, and `social_relationship_verified` (`n = 24`, evaluated only when class support $\ge 2$ classes with $\ge 2$ training instances), paired with a **shuffled-label control** per fold.

---

## 6. Results

### 6.1 Stage A — Executed Official Frozen BLT-1B Inference & Dynamic Patching Telemetry

All `24/24` utterances succeeded (`model_load_seconds = 36.657 s`; peak VRAM `26,441.55 MiB` allocated / `26,524.00 MiB` reserved; exact `record_ids` alignment verified; `0` NaN/Inf). First `3` records incurred `torch.compile(flex_attention, dynamic=True)` JIT compilation (`8,050.85 ms`, `13,210.94 ms`, `11,246.03 ms`); steady-state inference across `REC-004`..`REC-024` (`n = 21`) averaged **`74.91 ± 3.34 ms`** (`min 71.17 ms`, `max 85.86 ms`; overall median `74.53 ms`).

| Language | Records (`n`) | Mean UTF-8 Bytes (min–max) | Mean Byte NLL in nats (std) | Mean Entropy (`blt-entropy`) | Mean Patch Count (min–max) | Mean Patch Length in bytes (min–max) | Aggregate Bytes / Patch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Indonesian (`id`)** | `12` | `112.92` (`77–162`) | `1.2398` (`±0.2714`) | `1.7417` (`1.4463–2.0936`) | **`73.75`** (`49–87`) | **`1.562`** (`1.234–2.000`) | `1.531` |
| **English (`en`)** | `12` | `101.50` (`71–136`) | `0.8037` (`±0.1526`) | `0.8825` (`0.5927–1.1341`) | **`28.42`** (`16–39`) | **`3.777`** (`2.714–5.688`) | `3.572` |

**Key Stage A Observation (Entropy & Patching Asymmetry):** On communicative pairs of comparable UTF-8 byte length (`112.9` vs. `101.5` bytes), official `facebook/blt-entropy` assigns nearly **2× higher mean byte entropy** to Indonesian (`1.7417` vs. `0.8825`), triggering **2.60× more dynamic patches** (`73.75` vs. `28.42`) under the shared global threshold (`1.3354`). Consequently, Indonesian text is fragmented to **`1.56` bytes/patch** (approaching raw byte-by-byte segmentation) whereas English averages **`3.78` bytes/patch** (with max patches up to `24` bytes vs. `8` bytes in Indonesian), and Indonesian incurs higher byte NLL (`1.240` vs. `0.804` nats/byte, i.e., `1.789` vs. `1.160` bits/byte).

### 6.2 Stage C — Executed Representational Separation Pilot (`E1`: C0 vs. C1 vs. C2, LOSO CV)

Source: `outputs/experiments/blt1b_pilot/experiment_results.json` (`n = 24` human-reviewed pilot records, `6` scenarios, `9` exact alignment pairs, `proj_dim = 32`, `seed = 42`).

#### Primary Evaluation: Cross-Lingual Propositional Retrieval (Out-of-Fold, `n = 9` Exact Pairs)

| Config | Latent Dim | Recall@1 (`n=9`) | Recall@5 (`n=9`) | MRR (`n=9`) | Mean Pos / Neg Cosine | Shuffled-Pair Control R@1 / R@5 / MRR | Shuffled Control Pos / Neg Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** (Shared + pooled head) | `32` | **`0.8889`** (`8/9`) | `1.0000` | **`0.9444`** | `+0.6480` / `-0.0394` | `0.5556` / `0.8889` / `0.6741` | `+0.5278` / `+0.0688` |
| **C1** (Shared + ID/EN heads) | `32` | **`0.8889`** (`8/9`) | `1.0000` | **`0.9444`** | `+0.6480` / `-0.0394` | `0.5556` / `0.7778` / `0.6596` | `+0.3775` / `+0.0101` |
| **C2** (Factorized `16d+16d`) | `32` | `0.7778` (`7/9`) | `1.0000` | `0.8704` | `+0.6140` / `+0.0636` | `0.4444` / `1.0000` / `0.7222` | `+0.5477` / `+0.0189` |

*Control Interpretation Note:* Because the shuffled-pair control still applies a single shared linear matrix `W_prop_shuf` to both Indonesian and English vectors from the **same** frozen BLT-1B embedding space, pre-existing cross-lingual geometry yields above-chance shuffled retrieval (`0.4444–0.5556` vs. `1/9 = 0.1111` uniform chance). Training on the true exact pairs adds **`+0.3333` Recall@1** across every configuration (`0.5556 → 0.8889` for `C0`/`C1`; `0.4444 → 0.7778` for `C2`).

#### Secondary Evaluation: Pragmatic Information Preservation (Out-of-Fold LOSO, `n = 24`)

| Config | `directness` Acc [`Shuffled Ctrl`] | `register_verified` Acc [`Shuffled Ctrl`] | `social_relationship_verified` Acc [`Shuffled Ctrl`] |
| :--- | :---: | :---: | :---: |
| **C0** (Shared + pooled head) | **`0.6667`** [`0.4583`] | **`0.7083`** [`0.3333`] | `0.6667` [`0.3750`] |
| **C1** (Shared + ID/EN heads) | **`0.6667`** [`0.5000`] | `0.5417` [`0.4167`] | `0.6667` [`0.2500`] |
| **C2** (Factorized `16d+16d`) | `0.5833` [`0.5000`] | `0.6250` [`0.3750`] | **`0.7083`** [`0.4167`] |

#### Fold-Level LOSO Breakdown (`n_val = 4` Records per Held-Out Scenario)

| Held-Out Scenario | Exact Val Pairs | `C0` (Dir / Reg / Soc) | `C1` (Dir / Reg / Soc) | `C2` (Dir / Reg / Soc) |
| :--- | :---: | :---: | :---: | :---: |
| `SCN-001` | `1` | `1.00 / 1.00 / 1.00` | `0.75 / 0.75 / 0.75` | `0.75 / 0.75 / 0.75` |
| `SCN-002` | `2` | `0.50 / 0.50 / 1.00` | `0.50 / 0.50 / 1.00` | `0.50 / 0.50 / 1.00` |
| `SCN-003` | `2` | `1.00 / 1.00 / 0.50` | `1.00 / 0.75 / 0.50` | `0.75 / 1.00 / 0.50` |
| `SCN-004` | `2` | `0.50 / 0.50 / 0.50` | `0.75 / 0.25 / 0.75` | `0.50 / 0.50 / 0.75` |
| `SCN-005` | `0` *(both pairs partial)* | `0.75 / 0.50 / 0.50` | `0.50 / 0.50 / 0.50` | `0.50 / 0.50 / 0.50` |
| `SCN-006` | `2` | `0.25 / 0.75 / 0.50` | `0.50 / 0.50 / 0.50` | `0.50 / 0.50 / 0.75` |

*Reproducibility Check:* Re-running `scripts/run_blt1b_pilot.py --stage evaluate --proj-dim 32 --seed 42` locally on CPU using the imported `extracted_representations.npz` reproduced **100% of all real C0, C1, and C2 retrieval and pragmatic metrics identically** (only `C2` shuffled-label control differed by 1 sample on `SCN-001` due to LAPACK SVD sign convention differences across BLAS builds).

### 6.3 Not Evaluated
- Full LC-HBLT architecture or trainable local adapters, Experiments A/C/D, causal activation patching, secondary `local_encoder` probing, independent multi-annotator adjudication, and statistical significance testing.

---

## 7. Limitations

1. **Very Small Pilot Sample (`n = 24` records, `9` exact pairs across `5` scenarios):** On `n_val = 4` per fold, a single misclassified utterance shifts fold accuracy by `25` percentage points (`0.25`–`1.00` fold swing), and `1` retrieval miss shifts `Recall@1` by `11.1` percentage points (`8/9` vs `7/9`). **No statistical significance or general multilingual conclusions may be drawn.**
2. **Single-Researcher Pilot Labels (`human_reviewed_single`):** Labels are validated pilot reference annotations by one researcher, not independently adjudicated multi-annotator ground truth (`canonical_independently_adjudicated_pairs = 0`).
3. **Sample-Splitting Penalty on Language-Specific Heads (`C1` and `C2`):** Each LOSO training fold contains only `20` utterances (`10` Indonesian + `10` English). Fitting separate per-language classifiers (`C1`, `C2`) halves the training data per head (`~3–4` examples per class per language), and splitting `proj_dim = 32` into `16 + 16` halves the propositional subspace capacity in `C2` with only `7–9` training pairs per fold.
4. **Frozen Post-Hoc Linear Probing vs. End-to-End LC-HBLT:** `E1` probes frozen `global_transformer` mean-pooled patch vectors; it cannot repair upstream Indonesian over-segmentation (`1.56` bytes/patch) or learn language-conditioned local encoders.
5. **Self-Attention Backend Qualification:** Stage A ran with PyTorch `sdpa` rather than custom `xformers` block-causal kernels; while mathematically identical for single short utterances `< 512` bytes with no internal EOS markers, multi-document packed sequences would require block-diagonal masks.

---

## 8. Hypothesis-Level Conclusions

- **H1 (Predictability–abstraction mismatch) — Not formally tested in `E1`, but strongly motivated by Stage A telemetry:** Official `facebook/blt-entropy` fragmented Indonesian into `1.56` bytes/patch (`73.75` patches/utterance) vs. `3.78` bytes/patch (`28.42` patches/utterance) for length-matched English utterances. This directly motivates Experiment A's controlled study of cross-lingual entropy/patching allocation.
- **H2 (Pragmatic divergence) & H3 (Selective representation sharing) — Mixed / inconclusive at `n = 24` (neither confirmed nor refuted):**
  - Frozen official BLT-1B global representations **already encode substantial cross-lingual propositional and pragmatic signal** (all configs beat both shuffled-pair and shuffled-label controls).
  - However, **post-hoc linear factorization (`C2`) did not uniformly outperform pooled shared projection (`C0`) at `n = 24`:** `C2` achieved the highest `social_relationship_verified` accuracy (`0.7083` vs. `0.6667` for `C0`/`C1`), but trailed `C0` on cross-lingual retrieval (`0.7778` vs. `0.8889`, `1` additional miss out of `9`), `directness` (`0.5833` vs. `0.6667`), and `register_verified` (`0.6250` vs. `0.7083`), while `C1` matched `C0` on retrieval/directness/social relationship and dropped on `register_verified` (`0.5417`).
  - These mixed outcomes are consistent with severe per-language sample scarcity (`10` utterances/language/fold) and confirm that testing **H2**/**H3** requires a larger, independently adjudicated dataset and language-conditioned architecture components beyond frozen linear heads.
- **H4 (Hierarchical predictive advantage) — Not tested in `E1`.**

---

## 9. Overall Conclusion and Next Research Step

Experiment `E1` achieved its operational and scientific pilot goals: official Meta **`facebook/blt-1b`** + **`facebook/blt-entropy`** ran end-to-end in frozen `bfloat16` mode on an A100 GPU (`26,441.55 MiB` / `25.82 GiB` peak VRAM, `74.9 ms` steady-state latency), real representations were extracted and SHA-256 archived, and all three configurations (`C0`, `C1`, `C2`) were evaluated under leak-free LOSO cross-validation on researcher-annotated Indonesian–English data.

The pilot yields **two concrete empirical findings** to guide the next research phase:
1. **Severe Cross-Lingual Patching Asymmetry in Official BLT-1B:** Indonesian text receives `2.60×` more patches (`1.56` bytes/patch) than length-matched English (`3.78` bytes/patch) under BLT's shared entropy model — empirical motivation for **language-conditioned patching / local adaptation** (Level 0 of LC-HBLT).
2. **Post-Hoc Linear Factorization Requires Larger Sample Size & Upstream Adaptation:** Frozen BLT-1B representations support strong cross-lingual retrieval (`R@1 = 0.8889` in `C0`/`C1`) and above-control pragmatic decoding (`0.67–0.71`), but splitting a `20`-utterance training fold into language-specific post-hoc subspaces (`C2`) helps only `social_relationship_verified` (`0.7083`) while slightly hurting retrieval (`0.7778`), `directness` (`0.5833`), and `register_verified` (`0.6250`).

### Recommended Next Research Steps
1. **Expand the Indonesian–English pragmatic corpus** (targeting $\ge 150\text{–}300$ pairs across $\ge 25$ scenarios) and complete **independent multi-annotator adjudication** to unlock the canonical `get_eligible_alignment_pairs()` gate.
2. **Execute Experiment A (Patch-Boundary & Entropy Stress Test)** using the verified Colab A100 BLT-1B pipeline to measure whether Indonesian over-segmentation (`1.56` bytes/patch) correlates with morphological/pragmatic boundary misalignment.
3. **Evaluate parameter-matched trainable local adapters** (Level 0 / Experiment C) rather than purely frozen post-hoc linear splits once sufficient adjudicated pairs exist.
