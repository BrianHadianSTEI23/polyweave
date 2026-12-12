# PolyWeave — BLT-1B Experimental Pilot Report (`E1`)

**Experiment ID:** `E1 — Frozen BLT-1B Representational Separation Pilot`  
**Updated:** `2026-12-13` *(Post Proposition-Level Multi-Positive Alignment & Class-Support Correction; see [`proposition_alignment_correction.md`](proposition_alignment_correction.md))*  
**Backbone Executed:** Official Meta `facebook/blt-1b` + `facebook/blt-entropy` (`facebookresearch/blt`, frozen `torch.bfloat16` inference on external Colab `NVIDIA A100-SXM4-40GB`)  
**Current Execution Status:**
- **Stage A (External Colab A100 Frozen BLT-1B Inference & Feature Extraction):** **EXECUTED & PRESERVED** (`24/24` records succeeded on `NVIDIA A100-SXM4-40GB`; peak VRAM **`26,441.55 MiB` allocated** / **`26,524.00 MiB` reserved**; steady-state latency **`74.91 ± 3.34 ms`**; `0` NaNs/Infs in `extracted_representations.npz`; **no model substitution**). **Does not establish local RTX 3050 compatibility.**
- **Stage B (Single-Researcher Annotation Validation & Import):** **EXECUTED & PRESERVED** (`12/12` pairs / `24/24` records imported with `0` errors to `data/annotation/researcher_annotated_pilot.jsonl`; **`9` exact pairs across `5` unique propositions** admitted to `E1` pilot alignment, **`3` partial pairs** retained for pragmatic analysis only; canonical independently adjudicated count remains **`0`**).
- **Stage C (Corrected Proposition-Level Local CPU Evaluation on Saved Representations):** **EXECUTED & PASSED** on local workstation CPU (`12th Gen Intel(R) Core(TM) i5-12500H`) using the saved `extracted_representations.npz` without reloading BLT-1B. Uses symmetric **multi-positive InfoNCE grouped by canonical `proposition_id`** (with exact L2-normalization Jacobian), fold-consistent **proposition-level retrieval** against the fixed 9-candidate English bank, and **training-only pragmatic class-support filtering with explicit coverage reporting**; results saved to `experiment_results.json`.
- **Not Evaluated:** Full LC-HBLT training, Experiments A/C/D, independent multi-annotator adjudication, secondary `local_encoder` probing, and statistical significance testing.

> **Audit Note on Superseded Historical Runs:** Two earlier revisions are superseded and must not be cited as valid proposition-level results:
> 1. `a0a70ad` (cross-fold projection mixing + omitted L2-norm Jacobian): reported invalid `Recall@1 = 0.7778–0.8889` (`shuffled ctrl = 0.4444–0.5556`).
> 2. `93e245e` (one-to-one `pair_id` alignment/retrieval treating distinct pragmatic realizations of the same `proposition_id` as false negatives, plus unfiltered unsupported validation labels): reported pair-ID `Recall@1 = 0.1111` (`C0`/`C1`) and `0.3333` (`C2`).
> See [`evaluation_correction.md`](evaluation_correction.md) and [`proposition_alignment_correction.md`](proposition_alignment_correction.md) for the complete audit trail.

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
- **Stage C Hardware (Local CPU Execution):** Executed locally on the `i5-12500H` CPU over the saved `extracted_representations.npz` (`SHA-256: 753cb7d5...`); BLT-1B was not reloaded.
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
  - **Pilot Alignment Gate (`get_researcher_pilot_alignment_pairs()`):** Admits **`9` `exact` pairs** across **`5` unique canonical propositions**:
    - `PROP-001`: `PAIR-001` (`1` exact pair; `PAIR-002` is `partial` and excluded from alignment)
    - `PROP-002`: `PAIR-003`, `PAIR-004` (`2` exact pairs sharing one proposition across distinct pragmatic realizations)
    - `PROP-003`: `PAIR-005`, `PAIR-006` (`2` exact pairs)
    - `PROP-004`: `PAIR-007`, `PAIR-008` (`2` exact pairs)
    - `PROP-005`: `0` exact pairs (`PAIR-009`, `PAIR-010` are `partial` and retained for pragmatic evaluation only)
    - `PROP-006`: `PAIR-011`, `PAIR-012` (`2` exact pairs)
  - **Canonical Independently Adjudicated Gate Unchanged:** `get_eligible_alignment_pairs()` returns **`0/12`** pairs on both the seed and researcher-annotated files.

---

## 5. Experimental Methods, Fixed Parameters, and Controls (`E1` Stage C)

Implemented in `src/polyweave/blt_pilot.py` and executed on local CPU over the saved frozen `global_transformer` 2048-d representations:

### Fixed Experimental Parameters (Untuned)
- **Validation:** Leave-One-Scenario-Out (`LOSO`) cross-validation over the `6` scenarios (`20` train / `4` val records per fold; zero scenario, pair, or proposition leakage asserted per fold).
- **Random seed:** `42`
- **Total latent projection dimension:** `32`
- **Alignment projection (`W_prop`):** Symmetric **multi-positive InfoNCE grouped by canonical `proposition_id`** with exact L2-normalization Jacobian (`steps = 120`, `lr = 0.05`, `temperature = 0.2`, `l2_reg = 0.01`). Distinct exact pairs sharing a `proposition_id` are jointly treated as positives in both directions and never as negatives.
- **Pragmatic linear heads (Ridge classifier):** Closed-form multi-class Ridge regression (`l2_reg = 1.0`, minimum training class support `>= 2` determined from training data only, independently per language in `C1`/`C2`). Validation records whose true label is absent from the fold's supported training classes are explicitly excluded from both the real classifier and shuffled-label control and reported via coverage.
- **Retrieval candidate bank & protocol:** Fixed bank of all **`9` exact-pair English representations**. For every held-out Indonesian query in fold $f$, **both the query and all `9` English candidates are transformed using that single fold's projection matrix $W^{(f)}$**. Every English candidate sharing the query's canonical `proposition_id` is relevant (`Recall@k = 1` iff at least one relevant candidate appears in top-$k$; reciprocal rank uses the first relevant candidate; same-proposition candidates are never counted as negatives).

| Config | Representation & Head Structure | Total Latent Dim |
| :--- | :--- | :---: |
| **C0** | Shared `32`-d proposition-aligned projection (`W_prop`) + single pooled Ridge pragmatic classifier across Indonesian and English | `32` |
| **C1** | Same shared `32`-d projection (`W_prop`) + separate Indonesian and English Ridge pragmatic classifiers | `32` |
| **C2** | Factorized representation: `16`-d shared proposition-aligned projection (`W_prop`) + `16`-d per-language SVD pragmatic projections (`W_prag,id`, `W_prag,en`) orthogonalized against `W_prop` + separate Indonesian and English pragmatic classifiers | `32` (`16 + 16`) |

- **Controls:**
  - **Proposition-group-preserving shuffled control:** Permutes unique training `proposition_id` groups as blocks so members sharing a proposition remain grouped as positives against a mismatched target proposition group (never splitting same-proposition pairs into negatives), then evaluates via the same fold-specific projection protocol.
  - **Shuffled-label pragmatic control:** Evaluated on the exact same supported validation subset as the real classifier in each fold.

---

## 6. Results

### 6.1 Stage A — Executed Official Frozen BLT-1B Inference & Dynamic Patching Telemetry (External Colab A100)

All `24/24` utterances succeeded (`model_load_seconds = 36.657 s`; peak VRAM `26,441.55 MiB` allocated / `26,524.00 MiB` reserved; exact `record_ids` alignment verified; `0` NaN/Inf). First `3` records incurred `torch.compile(flex_attention, dynamic=True)` JIT compilation (`8,050.85 ms`, `13,210.94 ms`, `11,246.03 ms`); steady-state inference across `REC-004`..`REC-024` (`n = 21`) averaged **`74.91 ± 3.34 ms`** (`min 71.17 ms`, `max 85.86 ms`; overall median `74.53 ms`).

| Language | Records (`n`) | Mean UTF-8 Bytes (min–max) | Mean Byte NLL in nats (std) | Mean Entropy (`blt-entropy`) | Mean Patch Count (min–max) | Mean Patch Length in bytes (min–max) | Aggregate Bytes / Patch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Indonesian (`id`)** | `12` | `112.92` (`77–162`) | `1.2398` (`±0.2714`) | `1.7417` (`1.4463–2.0936`) | **`73.75`** (`49–87`) | **`1.562`** (`1.234–2.000`) | `1.531` |
| **English (`en`)** | `12` | `101.50` (`71–136`) | `0.8037` (`±0.1526`) | `0.8825` (`0.5927–1.1341`) | **`28.42`** (`16–39`) | **`3.777`** (`2.714–5.688`) | `3.572` |

**Stage A Observation (Entropy & Patching Asymmetry):** On communicative pairs of comparable UTF-8 byte length (`112.9` vs. `101.5` bytes), official `facebook/blt-entropy` assigns nearly **2× higher mean byte entropy** to Indonesian (`1.7417` vs. `0.8825`), triggering **2.60× more dynamic patches** (`73.75` vs. `28.42`) under the shared global threshold (`1.3354`).

### 6.2 Stage C — Corrected Proposition-Level Evaluation (`E1`: C0 vs. C1 vs. C2, LOSO CV on Local CPU)

Source: `outputs/experiments/blt1b_pilot/experiment_results.json` (`n = 24` human-reviewed pilot records, `6` scenarios, `9` exact pairs across `5` propositions, fixed `9`-candidate English bank, `proj_dim = 32`, `seed = 42`).

#### Primary Evaluation: Proposition-Level Cross-Lingual Retrieval (Multi-Positive by `proposition_id`, Fold-Consistent Projection, `n = 9` Queries)

| Config | Latent Dim | Recall@1 (`n=9`) | Recall@5 (`n=9`) | MRR (`n=9`) | Mean Pos / Neg Cosine | Shuffled-Group Ctrl R@1 / R@5 / MRR | Shuffled Ctrl Pos / Neg Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** (Shared `32d` + pooled head) | `32` | `0.4444` (`4/9`) | `0.8889` | `0.6148` | `+0.3941` / `+0.0100` | `0.0000` / `0.7778` / `0.3519` | `+0.1378` / `-0.0359` |
| **C1** (Shared `32d` + ID/EN heads) | `32` | `0.4444` (`4/9`) | `0.8889` | `0.6148` | `+0.3941` / `+0.0100` | `0.0000` / `1.0000` / `0.3889` | `+0.2356` / `-0.0622` |
| **C2** (Factorized `16d+16d`) | `32` | `0.6667` (`6/9`) | `0.8889` | `0.7444` | `+0.4140` / `+0.0030` | `0.2222` / `1.0000` / `0.5185` | `+0.3849` / `-0.0369` |

*Per-Query First-Relevant Ranks Across Held-Out Folds (Candidate Bank Size = 9):*
- **`C0` & `C1` (`32d` `W_prop`):** `PAIR-001: 3`, `PAIR-003: 1`, `PAIR-004: 2`, `PAIR-005: 6`, `PAIR-006: 5`, `PAIR-007: 1`, `PAIR-008: 3`, `PAIR-011: 1`, `PAIR-012: 1` (`4/9` at rank 1; `8/9` in top 5).
- **`C2` (`16d` `W_prop`):** `PAIR-001: 5`, `PAIR-003: 1`, `PAIR-004: 1`, `PAIR-005: 6`, `PAIR-006: 1`, `PAIR-007: 1`, `PAIR-008: 3`, `PAIR-011: 1`, `PAIR-012: 1` (`6/9` at rank 1; `8/9` in top 5).

#### Secondary Evaluation: Pragmatic Information Preservation (Out-of-Fold LOSO with Training-Only Class-Support Filtering & Coverage)

| Config | `directness` Acc [`Ctrl`] (Eval / Cov) | `register_verified` Acc [`Ctrl`] (Eval / Cov) | `social_relationship_verified` Acc [`Ctrl`] (Eval / Cov) |
| :--- | :---: | :---: | :---: |
| **C0** (Shared `32d` + pooled head) | `0.6667` [`0.4167`] (`24/24`, `1.00`) | `0.4167` [`0.2083`] (`24/24`, `1.00`) | `0.4583` [`0.5000`] (`24/24`, `1.00`) |
| **C1** (Shared `32d` + ID/EN heads) | `0.7500` [`0.3750`] (`24/24`, `1.00`) | `0.5833` [`0.3750`] (`24/24`, `1.00`) | `0.7500` [`0.5000`] (`20/24`, `0.8333`*) |
| **C2** (Factorized `16d+16d` + ID/EN heads) | `0.7083` [`0.3750`] (`24/24`, `1.00`) | `0.6667` [`0.3333`] (`24/24`, `1.00`) | `0.9000` [`0.3000`] (`20/24`, `0.8333`*) |

*\*Coverage Note (`social_relationship_verified` in `C1`/`C2`):* In `SCN-003` and `SCN-005`, splitting training folds by language leaves only `1` training record of `"unfamiliar"` per language (`< 2` minimum support). The `4` held-out `"unfamiliar"` validation records (`2 id + 2 en`) are therefore explicitly excluded from `C1` and `C2` (`20/24` evaluated, `4` excluded, `coverage = 0.8333` per language), whereas pooled `C0` retains `2` training records across both languages (`24/24` evaluated, `coverage = 1.00`). Direct comparisons on `social_relationship_verified` between `C0` (`1.00` coverage) and `C1`/`C2` (`0.8333` coverage) must account for this `4`-sample coverage difference.

#### Fold-Level LOSO Breakdown (`n_val_evaluated / n_val_total`)

| Held-Out Scenario | Exact Val Pairs | `C0` (Dir / Reg / Soc) | `C1` (Dir / Reg / Soc) | `C2` (Dir / Reg / Soc) |
| :--- | :---: | :---: | :---: | :---: |
| `SCN-001` | `1` | `0.50 / 0.75 / 0.75` (`4/4`) | `1.00 / 1.00 / 0.75` (`4/4`) | `1.00 / 1.00 / 1.00` (`4/4`) |
| `SCN-002` | `2` | `0.50 / 0.25 / 0.50` (`4/4`) | `0.50 / 0.25 / 1.00` (`4/4`) | `0.50 / 0.50 / 1.00` (`4/4`) |
| `SCN-003` | `2` | `1.00 / 0.50 / 0.25` (`4/4`) | `1.00 / 0.50 / 1.00` (`4,4,2/4`) | `1.00 / 1.00 / 1.00` (`4,4,2/4`) |
| `SCN-004` | `2` | `0.75 / 0.25 / 0.25` (`4/4`) | `0.75 / 0.50 / 0.50` (`4/4`) | `0.75 / 0.50 / 0.75` (`4/4`) |
| `SCN-005` | `0` *(both partial)* | `0.50 / 0.00 / 0.50` (`4/4`) | `0.50 / 0.50 / 1.00` (`4,4,2/4`) | `0.75 / 0.50 / 1.00` (`4,4,2/4`) |
| `SCN-006` | `2` | `0.75 / 0.75 / 0.50` (`4/4`) | `0.75 / 0.75 / 0.50` (`4/4`) | `0.25 / 0.50 / 0.75` (`4/4`) |

### 6.3 Not Evaluated
- Full LC-HBLT architecture or trainable local adapters, Experiments A/C/D, causal activation patching, secondary `local_encoder` probing, independent multi-annotator adjudication, and statistical significance testing.

---

## 7. Limitations

1. **Very Small Pilot Sample (`n = 24` records, `9` exact pairs across `5` propositions):** Each retrieval query represents `11.1` percentage points (`1/9`), and each validation record shifts pragmatic accuracy by `4.2–5.0` percentage points (`25%–50%` within a fold). **No statistical significance or general multilingual conclusions can be drawn.**
2. **Coverage Asymmetry on `social_relationship_verified` (`20/24` vs. `24/24`):** Separate per-language heads (`C1`, `C2`) exclude `4` `"unfamiliar"` validation records (`SCN-003` and `SCN-005`) due to `< 2` per-language training support, making `C0` (`1.00` coverage) and `C1`/`C2` (`0.8333` coverage) not strictly apples-to-apples on that attribute.
3. **High-Dimensional Low-Sample Regime (`d = 2048`, `7–8` training pairs per fold):** The `2`-query retrieval edge of `C2` (`6/9` vs. `4/9`) and its smaller `16`-d propositional bottleneck (`vs. 32`-d in `C0`/`C1`) may partly reflect reduced overfitting rather than a confirmed architectural advantage.
4. **Single-Researcher Pilot Labels (`human_reviewed_single`):** Labels are single-researcher working reference annotations, not independently adjudicated ground truth (`canonical_independently_adjudicated_pairs = 0`).
5. **External A100 Inference Does Not Establish Local RTX 3050 Feasibility:** Stage A required `26,441.55 MiB` VRAM on Colab A100; local host inference on the `4,096 MiB` RTX 3050 (`i5-12500H`, `7.48 GiB` RAM) remains infeasible under this setup.
6. **Frozen Post-Hoc Linear Probing vs. End-to-End LC-HBLT:** `E1` probes frozen `global_transformer` mean-pooled patch vectors; it does not train LC-HBLT or address upstream Indonesian over-segmentation (`1.56` bytes/patch).

---

## 8. Hypothesis-Level Conclusions

- **H1 (Predictability–abstraction mismatch) — Not formally tested in `E1`, observationally motivated by Stage A:** Official `facebook/blt-entropy` fragmented Indonesian into `1.56` bytes/patch (`73.75` patches/utterance) vs. `3.78` bytes/patch (`28.42` patches/utterance) for length-matched English utterances.
- **H2 (Pragmatic divergence) & H3 (Selective representation sharing) — Directional pilot signal consistent with selective separation, but inconclusive due to `n = 24` single-researcher sample size:**
  - When `W_prop` is trained via proposition-level multi-positive alignment (pulling distinct pragmatic realizations of the same `proposition_id` together), pooled `C0` suffers degraded pragmatic accuracy on `register_verified` (`0.4167`) and `social_relationship_verified` (`0.4583`, below its `0.5000` shuffled control), consistent with shared propositional alignment erasing pragmatic distinctions inside a single unfactorized subspace.
  - Orthogonalized language-conditioned pragmatic projections (`C2`) retain higher `register_verified` (`0.6667` vs. `0.4167` `C0` and `0.5833` `C1` at `1.00` coverage) and `social_relationship_verified` (`0.9000` vs. `0.7500` `C1` on the identical `20/24` covered subset, `ctrl = 0.3000`), while maintaining proposition-level retrieval (`Recall@1 = 0.6667`, `MRR = 0.7444` vs. `0.4444` / `0.6148` for `C0`/`C1`); `C1` leads on `directness` (`0.7500` vs. `0.7083` `C2` and `0.6667` `C0`).
  - Because this pilot has only `24` records (`9` exact pairs across `5` propositions), `human_reviewed_single` labels, and `0.8333` coverage on `social_relationship_verified` in `C1`/`C2`, these observations are **exploratory pilot evidence only** — neither confirming nor proving **H2** or **H3**.
- **H4 (Hierarchical predictive advantage) — Not tested in `E1`.**

---

## 9. Overall Conclusion and Next Research Step

Correcting the alignment objective and retrieval metric to respect canonical `proposition_id` groups resolved the false-negative contradiction between E1's loss function and PolyWeave's core research design, while training-only class-support filtering made pragmatic coverage explicit. In this `n = 24` frozen BLT-1B pilot, proposition-level alignment exposes a concrete empirical trade-off between cross-lingual propositional invariance and pragmatic preservation inside a single shared linear space (`C0`), with orthogonalized factorized projections (`C2`) showing encouraging but statistically non-conclusive retention across both objectives.

### Recommended Next Research Steps
1. **Expand the Indonesian–English pragmatic corpus** ($\ge 150\text{–}300$ pairs across $\ge 25$ scenarios, ensuring $\ge 4$ per-language training instances for every pragmatic class including `"unfamiliar"`) and obtain **independent multi-annotator adjudication** to unlock `get_eligible_alignment_pairs()`.
2. **Execute Experiment A (Entropy & Patch-Boundary Stress Testing)** on Indonesian vs. English utterances to test whether BLT's `1.56` bytes/patch Indonesian fragmentation disrupts morphological and pragmatic boundary representation.
3. **Advance to parameter-matched trainable local adapters and selective sharing** (Experiment C) once an independently adjudicated dataset is ready.
