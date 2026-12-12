# PolyWeave — E1 Proposition-Level Alignment and Reporting Correction Audit

**Date:** `2026-12-13`  
**Starting Commit:** `93e245ebb7300f058142828aa795264b5a9c8186`  
**Scope:** Final narrowly scoped methodological correction to Stage C (`src/polyweave/blt_pilot.py`) and stale notebook Stage C output cleanup (`notebooks/polyweave_e1_blt1b_colab_a100.ipynb`), preserving all existing Stage A A100 features, Stage B single-researcher annotations, seed records, canonical eligibility gate, L2-normalization Jacobian fix, and fold-specific retrieval projection fix.

---

## 1. Root Cause: The `proposition_id` False-Negative Problem

In PolyWeave's dataset schema (`docs/dataset_card.md`, `docs/annotation_guidelines.md`), `proposition_id` identifies the canonical shared underlying proposition, whereas distinct `pair_id` values sharing one `proposition_id` express different pragmatic realizations (e.g., formal vs. casual register or superior vs. peer relationship).

In `data/annotation/researcher_annotated_pilot.jsonl`, the `9` exact alignment-eligible pairs span `5` unique propositions:
- `PROP-001`: `PAIR-001` (`1` exact pair; `PAIR-002` is `partial` and excluded from alignment)
- `PROP-002`: `PAIR-003`, `PAIR-004` (`2` exact pairs)
- `PROP-003`: `PAIR-005`, `PAIR-006` (`2` exact pairs)
- `PROP-004`: `PAIR-007`, `PAIR-008` (`2` exact pairs)
- `PROP-006`: `PAIR-011`, `PAIR-012` (`2` exact pairs)
*(Note: `PROP-005` contains `PAIR-009` and `PAIR-010`, both `partial`, excluded from alignment and retained for pragmatic evaluation.)*

Because `8/9` exact pairs belong to 2-pair proposition groups, the previous one-to-one `pair_id` InfoNCE objective and retrieval metric treated distinct pragmatic realizations of the **same proposition** as **negatives**, directly conflicting with PolyWeave's central research hypothesis.

---

## 2. Corrections Implemented (`src/polyweave/blt_pilot.py`)

### Correct A — Symmetric Multi-Positive InfoNCE by `proposition_id` (Preserving Exact L2-Norm Jacobian)
- Added `_build_proposition_positive_mask()` and `_masked_row_logsumexp_and_softmax()` and upgraded `_symmetric_infonce_loss_and_grad()` to optimize:
  $$\mathcal{L}_{i \rightarrow e} = -\frac{1}{N} \sum_i \log \frac{\sum_{j \in P(i)} \exp(s_{ij}/T)}{\sum_j \exp(s_{ij}/T)}, \qquad P(i) = \{j : \operatorname{proposition\_id}(j) = \operatorname{proposition\_id}(i)\}$$
  averaged symmetrically with $\mathcal{L}_{e \rightarrow i}$ plus $\frac{\lambda}{2}\|W\|_F^2$.
- The log-sum-exp numerator gradient distributes probability across the full positive set via the masked positive softmax $q_{\mathrm{i2e}}$ and $q_{\mathrm{e2i}}$ rather than a one-hot diagonal, while retaining the exact L2-normalization Jacobian $\partial L / \partial u = (g - z(z^\top g)) / \max(\|u\|_2, \epsilon)$ on both Indonesian and English paths.
- Fixed untuned parameters preserved: `steps = 120`, `lr = 0.05`, `temperature = 0.2`, `alignment_l2_reg = 0.01`, `pragmatic_l2_reg = 1.0`, `proj_dim = 32`, `seed = 42`.
- **Gradient Verification:** Updated `test_symmetric_infonce_analytical_gradient_matches_central_finite_differences` with `["PROP-A", "PROP-A", "PROP-B", "PROP-C"]`; verified analytical $\partial L / \partial W$ matches central finite differences (`eps = 1e-6`, `rtol = 1e-5`, `atol = 1e-7`) across `l2_reg in {0.0, 0.01, 0.35}`, verified $\lambda W$ regularization, L2-norm scale invariance, Indonesian/English directional sensitivity, and strict loss difference vs. identity-only 1-to-1 InfoNCE.

### Correct B — Proposition-Level Multi-Positive Retrieval & Group-Preserving Shuffled Control
- Updated `_evaluate_fold_retrieval_queries()` and `_aggregate_fold_retrieval_results()`:
  - **Fold-specific projection preserved:** For every held-out Indonesian query in fold $f$, both the query and all `9` fixed exact-pair English candidates are transformed using that fold's single projection matrix $W^{(f)}$.
  - **Relevance criterion:** English candidate $j$ is positive iff $\operatorname{proposition\_id}_{\mathrm{EN}}(j) = \operatorname{proposition\_id}_{\mathrm{ID}}(i)$. Same-proposition candidates are never counted as negatives.
  - **Metrics:** `Recall@k = 1` when at least one relevant candidate appears in top-$k$; reciprocal rank uses the 1-indexed rank of the first relevant candidate; mean positive/negative cosines average over positive vs. non-relevant candidate pairs respectively.
- **Shuffled Control:** Permutes unique training `proposition_id` groups as whole blocks (guaranteeing a non-identity permutation when $\ge 2$ groups exist) so members of the same proposition remain grouped as positives and are never forced apart as negatives.
- **Regression Test Added:** `test_multi_positive_proposition_retrieval_treats_shared_proposition_as_positive` verifies two distinct pairs sharing `PROP-001` are both scored as positives, `PROP-002` is the sole negative, and query + candidate bank share a non-identity fold rotation.

### Correct C — Pragmatic Training-Only Class-Support Filtering & Coverage Reporting
- Updated pragmatic evaluation in `run_e1_representational_pilot()` so supported classes (`count >= 2`) are determined strictly from training data (pooled for `C0`, independently per language for `C1`/`C2`), and validation records whose true label is absent from the fold's supported training classes are **explicitly excluded** from both the real classifier and shuffled-label control rather than silently scored as errors.
- Reports `n_total_validation`, `n_evaluated`, `n_excluded_unsupported`, `coverage`, and `per_language_coverage` in `experiment_results.json`.
- **Actual Impact on Pilot Data:** On `social_relationship_verified`, `C1` and `C2` exclude `4` `"unfamiliar"` validation records (`2` in `SCN-003`, `2` in `SCN-005`, where per-language training support is `1 < 2`), yielding `20/24` evaluated (`coverage = 0.8333`) vs. `24/24` (`coverage = 1.00`) for pooled `C0`. `directness` and `register_verified` retain `24/24` (`coverage = 1.00`) across all configurations.
- **Regression Test Added:** `test_pragmatic_evaluation_excludes_unsupported_validation_classes_and_reports_coverage` confirms unsupported validation classes are excluded and reported cleanly across `C0`, `C1`, and `C2`.

### Notebook Stale Output Cleanup (`notebooks/polyweave_e1_blt1b_colab_a100.ipynb`)
- Cleared Cell 14's stale `a0a70ad` Stage C output and added an explicit audit note in Cell 13 pointing to the corrected local CPU Stage C artifacts, while preserving all valid Stage A A100 hardware and inference outputs unchanged.

---

## 3. Corrected Stage C Metrics (Local CPU Execution on Saved A100 Features)

Command executed:
```bash
/home/brian-hadian/.cache/polyweave_blt/.venv/bin/python scripts/run_blt1b_pilot.py \
  --stage evaluate \
  --annotated-jsonl data/annotation/researcher_annotated_pilot.jsonl \
  --proj-dim 32 --seed 42
```

### Proposition-Level Cross-Lingual Retrieval (`n = 9` Queries, Fixed 9-Candidate English Bank)

| Config | Recall@1 | Recall@5 | MRR | Mean Pos / Neg Cosine | Shuffled-Group Ctrl R@1 / R@5 / MRR | Shuffled Ctrl Pos / Neg Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | `0.4444` (`4/9`) | `0.8889` | `0.6148` | `+0.3941` / `+0.0100` | `0.0000` / `0.7778` / `0.3519` | `+0.1378` / `-0.0359` |
| **C1** | `0.4444` (`4/9`) | `0.8889` | `0.6148` | `+0.3941` / `+0.0100` | `0.0000` / `1.0000` / `0.3889` | `+0.2356` / `-0.0622` |
| **C2** | `0.6667` (`6/9`) | `0.8889` | `0.7444` | `+0.4140` / `+0.0030` | `0.2222` / `1.0000` / `0.5185` | `+0.3849` / `-0.0369` |

### Pragmatic Information Preservation (LOSO CV with Coverage)

| Config | `directness` Acc [`Ctrl`] (Eval / Cov) | `register_verified` Acc [`Ctrl`] (Eval / Cov) | `social_relationship_verified` Acc [`Ctrl`] (Eval / Cov) |
| :--- | :---: | :---: | :---: |
| **C0** | `0.6667` [`0.4167`] (`24/24`, `1.00`) | `0.4167` [`0.2083`] (`24/24`, `1.00`) | `0.4583` [`0.5000`] (`24/24`, `1.00`) |
| **C1** | `0.7500` [`0.3750`] (`24/24`, `1.00`) | `0.5833` [`0.3750`] (`24/24`, `1.00`) | `0.7500` [`0.5000`] (`20/24`, `0.8333`) |
| **C2** | `0.7083` [`0.3750`] (`24/24`, `1.00`) | `0.6667` [`0.3333`] (`24/24`, `1.00`) | `0.9000` [`0.3000`] (`20/24`, `0.8333`) |

---

## 4. Verification Tests & Preserved Artifact Checksums

- **Python / Pytest:** `Python 3.13.18`, `pytest 9.2.0` (`/home/brian-hadian/.cache/polyweave_blt/.venv/bin/python`)
- **Command:**
  ```bash
  /home/brian-hadian/.cache/polyweave_blt/.venv/bin/python -m pytest -v
  ```
- **Result:** `collected 40 items` — **`40 passed, 0 failed, 0 skipped`** (`3.44 s`, exit code `0`), including all focused regression tests:
  - `tests/test_pilot_pipeline.py::test_symmetric_infonce_analytical_gradient_matches_central_finite_differences` (`PASSED`)
  - `tests/test_pilot_pipeline.py::test_loso_retrieval_uses_single_fold_projection_for_full_candidate_bank` (`PASSED`)
  - `tests/test_pilot_pipeline.py::test_multi_positive_proposition_retrieval_treats_shared_proposition_as_positive` (`PASSED`)
  - `tests/test_pilot_pipeline.py::test_pragmatic_evaluation_excludes_unsupported_validation_classes_and_reports_coverage` (`PASSED`)
- **Dataset Validator (`python3 scripts/validate_dataset.py --check-splits`):** `valid: true`, `24` records, `0` errors, `splits_checked: true` (exit code `0`).
- **Preserved Stage A & Stage B Artifact Checksums (SHA-256 Verified Unchanged):**
  - `outputs/experiments/blt1b_pilot/extracted_representations.npz`: `753cb7d5165114c1e3f37b8bd78b15ea7cf2d209ca10ae5f8769b9838f22f634`
  - `outputs/experiments/blt1b_pilot/inference_benchmark.json`: `b0e86164a7b07403653215601d55847ea2f4dbccd4a4af842d58ccfa8189dc0a`
  - `data/seed/id_en_pragmatic_seed.jsonl`: `f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`
  - `data/annotation/researcher_annotated_pilot.jsonl`: `2e093a2c5315db66c26bfc0ba3c6058d6255058952f932b6dcf3b6db6656a875`

---

## 5. Limitations

- Small single-researcher pilot (`n = 24` records, `9` exact pairs across `5` propositions, `native_review_status = "human_reviewed_single"`, `canonical_independently_adjudicated_pairs = 0`); no statistical significance or general multilingual claims.
- Coverage differs between `C0` (`24/24`, `1.00`) and `C1`/`C2` (`20/24`, `0.8333`) on `social_relationship_verified` due to `4` excluded `"unfamiliar"` validation records.
- High-dimensional low-sample linear projection (`2048`-d inputs, `7–8` training pairs per fold) means `C2`'s `16`-d bottleneck may partially benefit from lower dimensionality rather than confirmed architectural superiority.
- Stage A ran on external Colab A100 (`26,441.55 MiB` peak VRAM) and does not establish RTX 3050 compatibility.
