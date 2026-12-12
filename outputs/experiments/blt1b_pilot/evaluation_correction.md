# PolyWeave — E1 Evaluation-Correctness Audit (`a0a70ad` Correction Round)

**Date:** `2026-12-13`  
**Starting Commit:** `a0a70ad2bfc89429d1db2a872ec8de9ef26e79de`  
**Scope:** Targeted algorithmic and reporting correction of Stage C (`src/polyweave/blt_pilot.py`) using the already extracted frozen official Meta `facebook/blt-1b` representations (`outputs/experiments/blt1b_pilot/extracted_representations.npz`, `SHA-256: 753cb7d5...`). Stage A BLT-1B inference was **not** rerun, and all seed/researcher dataset files were preserved unchanged.

---

## 1. Two Bugs Identified and Corrected

### Bug A — Missing L2-Normalization Jacobian in Symmetric InfoNCE Gradient (`src/polyweave/blt_pilot.py`)
- **Defect:** `_fit_linear_alignment_projection()` computed $u = XW$ and $z = u / \max(\|u\|_2, \epsilon)$, then passed $g = \partial L / \partial z$ directly into $X^\top g$, omitting the derivative of L2 normalization $\partial z / \partial u$.
- **Correction:** Factored out `_symmetric_infonce_loss_and_grad()` and `_l2_norm_backward()` applying the exact Jacobian-vector product to both Indonesian and English paths before accumulating $\partial L / \partial W$:
  $$\frac{\partial L}{\partial u} = \frac{g - z(z^\top g)}{\max(\|u\|_2, \epsilon)}, \qquad \frac{\partial L}{\partial W} = X_{\mathrm{id}}^\top \frac{\partial L}{\partial u_{\mathrm{id}}} + X_{\mathrm{en}}^\top \frac{\partial L}{\partial u_{\mathrm{en}}} + \lambda W$$
- **Regression Test Added:** `test_symmetric_infonce_analytical_gradient_matches_central_finite_differences` in `tests/test_pilot_pipeline.py` verifies analytical $\partial L / \partial W$ against central finite differences (`eps = 1e-6`, `rtol = 1e-5`, `atol = 1e-7`) across `l2_reg in {0.0, 0.01, 0.35}`, checks the exact $\lambda W$ regularization term, checks scale-invariance and individual Indonesian/English directional contributions, and verifies monotonic loss reduction under gradient descent.

### Bug B — Cross-Fold Projection Mixing in Out-of-Fold LOSO Retrieval (`src/polyweave/blt_pilot.py`)
- **Defect:** `run_e1_representational_pilot()` previously concatenated `x_va_id @ W^(f)` and `x_va_en @ W^(f)` across folds $f$ and computed one global similarity matrix, comparing queries projected by $W^{(f)}$ against English candidates projected by *other* folds' projection matrices $W^{(f')}$. Because random fold initializations are nearly orthogonal across folds, same-fold pairs had artificially inflated similarity even under shuffled targets (producing the invalid `0.7778–0.8889` real and `0.4444–0.5556` shuffled Recall@1 values in commit `a0a70ad`).
- **Correction:** Added `_evaluate_fold_retrieval_queries()` and `_aggregate_fold_retrieval_results()`. Using one fixed English candidate bank containing all **`9` exact-pair English representations**, each held-out Indonesian query in fold $f$ is scored against **all `9` English candidates transformed by that same fold's projection matrix $W^{(f)}$** (and identically with $W_{\mathrm{shuf}}^{(f)}$ for the shuffled-pair control). Per-query ranks and cosine summaries are then aggregated across all `9` held-out queries.
- **Regression Test Added:** `test_loso_retrieval_uses_single_fold_projection_for_full_candidate_bank` in `tests/test_pilot_pipeline.py` uses deliberately sign-flipped fold projections (`+I` vs `-I`) on a 2-scenario / 4-pair fixture where buggy cross-fold mixing provably scores `Recall@1 = 0.0`, while verifying that `run_e1_representational_pilot()` achieves `Recall@1 = 1.0` by projecting the entire candidate bank with the current fold's projection.

---

## 2. Parameter Metadata and Hardware Provenance Corrections

- **Explicit Separated Regularization Metadata (`experiment_results.json`):** Previously reported only a single top-level `l2_reg: 1.0`. Now explicitly separates:
  - `alignment_projection`: `steps = 120`, `lr = 0.05`, `temperature = 0.2`, `l2_reg = 0.01` (`objective = "symmetric_infonce_with_exact_l2_norm_jacobian"`).
  - `pragmatic_ridge_classifier`: `l2_reg = 1.0`.
  - `retrieval_evaluation`: `candidate_bank_size = 9` (`fixed_exact_pair_english_candidates`), `single_fold_projection_applied_to_query_and_full_candidate_bank`.
  - `proj_dim = 32`, `seed = 42`, `cv = "LOSO_by_scenario_id"`.
- **Hardware Provenance (`environment.md` & `research_report.md`):**
  - Explicitly separated Stage A (external Google Colab Pro `NVIDIA A100-SXM4-40GB`), Stage B (single-researcher local CSV annotations), and Stage C (local workstation CPU evaluation on saved `extracted_representations.npz`).
  - Explicitly distinguished the intended target CPU in the task spec (`Intel Core Ultra 7`) from the actual measured local CPU (`12th Gen Intel(R) Core(TM) i5-12500H`, verified via `lscpu`).
  - Explicitly stated that the Colab A100 execution (`26,441.55 MiB` peak VRAM) does **not** establish local RTX 3050 (`4,096 MiB` VRAM) compatibility.
  - Replaced "independently reproduced" phrasing with accurate description of re-executing the Stage C pipeline locally on CPU using the saved Stage A features.

---

## 3. Corrected Stage C Metrics (`outputs/experiments/blt1b_pilot/experiment_results.json`)

Command executed:
```bash
/home/brian-hadian/.cache/polyweave_blt/.venv/bin/python scripts/run_blt1b_pilot.py \
  --stage evaluate \
  --annotated-jsonl data/annotation/researcher_annotated_pilot.jsonl \
  --proj-dim 32 --seed 42
```

### Primary: Cross-Lingual Propositional Retrieval (`n = 9` Queries, Fixed 9-Candidate English Bank, Fold-Consistent Projection)

| Config | Recall@1 (`n=9`) | Recall@5 (`n=9`) | MRR (`n=9`) | Mean Pos / Neg Cosine | Shuffled Ctrl R@1 / R@5 / MRR | Shuffled Ctrl Pos / Neg Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | `0.1111` (`1/9`) | `1.0000` | `0.4537` | `+0.4947` / `+0.0122` | `0.0000` / `0.7778` / `0.3519` | `+0.2795` / `+0.0077` |
| **C1** | `0.1111` (`1/9`) | `1.0000` | `0.4537` | `+0.4947` / `+0.0122` | `0.0000` / `0.7778` / `0.2759` | `+0.0549` / `+0.0003` |
| **C2** | `0.3333` (`3/9`) | `1.0000` | `0.5537` | `+0.5245` / `+0.0106` | `0.1111` / `0.8889` / `0.3407` | `+0.1962` / `-0.0145` |

*Invalidated `a0a70ad` values (superseded — do not cite as valid):* C0/C1 R@1 `0.8889` (ctrl `0.5556`), C2 R@1 `0.7778` (ctrl `0.4444`). Notice that after fixing cross-fold mixing, shuffled-pair control R@1 dropped from `0.4444–0.5556` to `0.0000–0.1111` (matching `1/9 = 0.1111` chance).

### Secondary: Pragmatic Information Preservation (LOSO CV, `n = 24`)

| Config | `directness` [`Ctrl`] | `register_verified` [`Ctrl`] | `social_relationship_verified` [`Ctrl`] |
| :--- | :---: | :---: | :---: |
| **C0** | `0.7500` [`0.3750`] | `0.6667` [`0.4583`] | `0.7500` [`0.4167`] |
| **C1** | `0.8333` [`0.5000`] | `0.5417` [`0.4167`] | `0.6667` [`0.3333`] |
| **C2** | `0.7083` [`0.4583`] | `0.6667` [`0.5000`] | `0.7500` [`0.4167`] |

---

## 4. Verification Test Execution Summary

- **Python / Pytest:** `Python 3.13.18`, `pytest 9.2.0` (`/home/brian-hadian/.cache/polyweave_blt/.venv/bin/python`)
- **Command:**
  ```bash
  /home/brian-hadian/.cache/polyweave_blt/.venv/bin/python -m pytest -v
  ```
- **Results:** `collected 38 items` — **`38 passed, 0 failed, 0 skipped`** (`1.60 s`, exit code `0`), including both new regression tests:
  - `tests/test_pilot_pipeline.py::test_symmetric_infonce_analytical_gradient_matches_central_finite_differences` (`PASSED`)
  - `tests/test_pilot_pipeline.py::test_loso_retrieval_uses_single_fold_projection_for_full_candidate_bank` (`PASSED`)
- **Dataset Validator (`python3 scripts/validate_dataset.py --check-splits`):** `valid: true`, `24` records, `0` errors, `splits_checked: true` (exit code `0`).
- **Preserved Artifact Checksums (SHA-256 Verified Unchanged):**
  - `outputs/experiments/blt1b_pilot/extracted_representations.npz`: `753cb7d5165114c1e3f37b8bd78b15ea7cf2d209ca10ae5f8769b9838f22f634`
  - `data/seed/id_en_pragmatic_seed.jsonl`: `f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`
  - `data/annotation/researcher_annotated_pilot.jsonl`: `2e093a2c5315db66c26bfc0ba3c6058d6255058952f932b6dcf3b6db6656a875`

---

## 5. Remaining Limitations

- Pilot sample remains `24` utterances (`9` exact pairs across `5` scenarios; `3` partial pairs), all `human_reviewed_single` (`canonical_independently_adjudicated_pairs = 0`).
- `C0`/`C1`/`C2` comparisons remain inconclusive and not statistically significant (`p >> n` with `2048`-d features and `7–8` training pairs per fold).
- Stage A relied on external Colab A100 (`26,441.55 MiB` VRAM); local RTX 3050 compatibility is not established.
- Full LC-HBLT architecture, Experiments A/C/D, and independent multi-annotator adjudication remain future work.
