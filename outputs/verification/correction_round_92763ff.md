# PolyWeave Final Integrity Pass — Verification Evidence (`92763ff`)

**Verification Timestamp:** `2026-12-13T02:41+07:00`  
**Repository:** `BrianHadianSTEI23/polyweave` (`/home/brian-hadian/vs-code-data/Python/polyweave`)  
**Scope:** Bibliographic integrity fix (removal of unverified Zhang et al. DOI) and executed verification of existing tests, provisional dataset invariants, pair-level `L_content` eligibility, IEEE PDF compilation, and website link/metadata consistency.

> **Epistemic Boundary:** Every result reported below under executed commands reflects actual command execution on this host. No model training, no dataset expansion, no human annotation simulation, and no empirical evaluation of LC-HBLT or external models occurred.

---

## 1. Starting Commit

- **Starting commit SHA:** `92763ff19ca0172c5153b1d007c5189589b085ce` (`main`)
- **Working tree at start:** Clean (`git status --short` returned empty).

---

## 2. Files Modified / Created

- **Modified:**
  - `paper/references.bib` — Removed unverified `doi = {10.18653/2026.emnlp-main.1838}` from `zhang2026oneform`; preserved verified authors, title, venue, year, pages (`41808--41824`), and official ACL Anthology URL (`https://aclanthology.org/2026.emnlp-main.1838/`).
  - `docs/related_work.md` — Replaced `DOI: 10.18653/2026.emnlp-main.1838` with `ACL Anthology: https://aclanthology.org/2026.emnlp-main.1838/`.
  - `index.html` — Removed the unverified DOI hyperlink from the Zhang et al. (EMNLP 2026) reference entry, retaining the official ACL Anthology hyperlink (`https://aclanthology.org/2026.emnlp-main.1838/`).
  - `paper/build/paper.pdf` — Recompiled after BibTeX correction.
- **Created:**
  - `outputs/verification/correction_round_92763ff.md` (this report).
- **Unchanged (Verified):**
  - `data/seed/id_en_pragmatic_seed.jsonl` (`SHA-256: f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842`, identical to base commits `2956541` and `92763ff`).
  - `.github/workflows/pages.yml` (untouched).

---

## 3. Corrected Reference Information

- **Citation Key:** `zhang2026oneform`
- **Authors:** Muge Zhang, Aaron Jencks, Krishna Badikela, Yulia Tsvetkov, and Sachin Kumar
- **Title:** *One Form to Transfer Them All: Pretraining Multilingual Language Models Beyond Native Orthography*
- **Venue / Year / Pages:** *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2026, pp. 41808–41824 (Peer-reviewed)
- **Official Record URL:** `https://aclanthology.org/2026.emnlp-main.1838/`
- **Correction Applied:** Removed unverified DOI `10.18653/2026.emnlp-main.1838` from `paper/references.bib`, `docs/related_work.md`, `index.html`, and regenerated `paper/build/paper.pdf`. No replacement guessed DOI was added.
- **Repository-Wide Verification Command:** `grep -rn "10.18653/2026.emnlp-main.1838" --exclude-dir=.git --exclude-dir=build .` → **0 matches (`NONE`)**.

---

## 4. Executed Test Suite Results

- **Project Python Environment:** `/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python`
  - **Python version (venv):** `Python 3.13.18`
  - **Pytest version:** `pytest 9.2.0`
  - **System `python3` version (used for CLI stdlib scripts):** `Python 3.10.12`
- **Exact Test Command:**
  ```bash
  /home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python -m pytest -v
  ```
- **Observed Results:**
  - **Collected:** `31` tests across all 5 test files (`tests/test_alignment_eligibility.py`, `tests/test_pair_integrity.py`, `tests/test_schema.py`, `tests/test_splitting.py`, `tests/test_utf8_alignment.py`)
  - **Passed:** `31`
  - **Failed:** `0`
  - **Skipped:** `0`
  - **Duration:** `0.11s`
  - **Exit Code:** `0`

---

## 5. Executed Dataset Validation & Summary Output

### Command 1 — Validator
```bash
python3 scripts/validate_dataset.py --check-splits
```
- **Exit Code:** `0`
- **Observed Output Summary:**
  - `"valid": true`
  - `"record_count": 24`
  - `"error_count": 0`
  - `"warning_count": 1` (`"24/24 records are provisional (synthetic_provisional or machine_candidate) and NOT independently validated ground truth."`)
  - `"splits_checked": true` (zero scenario, pair, or proposition leakage)

### Command 2 — Summary Generator
```bash
python3 scripts/summarize_dataset.py --json-out outputs/seed_dataset_summary.json
```
- **Exit Code:** `0`
- **Observed Metrics (`outputs/seed_dataset_summary.json`):**
  - `total_records`: `24` (`12 id`, `12 en`)
  - `unique_scenarios`: `6`
  - `unique_pairs`: `12`
  - `unique_propositions`: `6`
  - `provisional_records`: `24` (`native_review_status: synthetic_provisional` for all 24 records)
  - `ground_truth_eligible_records`: `0`
  - `ground_truth_eligible_pairs`: `0`
  - `is_validated_ground_truth`: `false`
  - `utf8_stats`: `2,425` Unicode chars, `2,537` UTF-8 bytes, `23` multibyte records, `62` multibyte chars, `60` verified UTF-8 marker spans
  - `grouped_split_preview` (`seed=42`): `train: 16`, `val: 4`, `test: 4`

---

## 6. Executed Pair-Level Alignment Eligibility Results

- **Exact Command:**
  ```bash
  /home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python -m pytest -v tests/test_alignment_eligibility.py
  ```
- **Exit Code:** `0` (`8 passed in 0.08s`, `0 failed`, `0 skipped`).
- **Direct Provisional Seed Check:**
  ```bash
  PYTHONPATH=src python3 -c "from polyweave.dataset import load_jsonl_records; from polyweave.validation import get_eligible_alignment_pairs; recs = load_jsonl_records('data/seed/id_en_pragmatic_seed.jsonl'); print('seed_records:', len(recs), 'eligible_pairs:', len(get_eligible_alignment_pairs(recs)))"
  ```
  - **Observed Output:** `seed_records: 24 eligible_pairs: 0`
- **Confirmed Behaviors (Synthetic Unit-Test Fixtures Only):**
  - Valid independently adjudicated exact `id`–`en` pair → accepted.
  - All 12 provisional seed pairs → rejected (`0/12` eligible).
  - `human_reviewed_single` pairs and asymmetric review-status pairs → rejected.
  - One-sided `non_equivalent` pairs and `verified_propositional_equivalent` paired with `partial`/`non_equivalent` → rejected.
  - Missing member and mismatched `proposition_id` pairs → rejected.

---

## 7. Executed IEEE PDF Compilation Status

- **Exact Build Sequence (in `paper/`):**
  ```bash
  rm -rf build/*
  pdflatex -interaction=nonstopmode -output-directory=build main.tex
  BIBINPUTS=. BSTINPUTS=. bibtex build/main
  pdflatex -interaction=nonstopmode -output-directory=build main.tex
  pdflatex -interaction=nonstopmode -output-directory=build main.tex
  cp build/main.pdf build/paper.pdf
  ```
- **Observed Status:** **Succeeded (`Exit Code 0`).**
- **Artifact Inspection (`pdfinfo paper/build/paper.pdf`):**
  - **Pages:** `9`
  - **Page size:** `612 x 792 pts (letter)`
  - **File size:** `394,473 bytes`
  - **Log check (`grep -E "Warning|Error|Undefined" build/main.log`):** `NONE` (zero undefined citations, zero undefined references, zero LaTeX/hyperref warnings).
- **Verified `.bbl` Entry (`zhang2026oneform`):** Contains verified authors, title, EMNLP 2026 venue, pages `41,808--41,824`, `peer-reviewed`, and `[Online]. Available: \url{https://aclanthology.org/2026.emnlp-main.1838/}` with **no DOI field**.

---

## 8. Executed Website Consistency & Link-Check Results

- **Local Relative Asset & Document Link Audit (`index.html`):** Checked `17` relative links (`href`/`src`) on disk → **0 broken**.
- **External Literature & Repository Links (`index.html`):** Verified `22` external links present:
  - Canonical repository URL: `https://github.com/BrianHadianSTEI23/polyweave`
  - Canonical GitHub Pages URL (`CITATION.cff` and `README.md`): `https://brianhadianstei23.github.io/polyweave/`
  - Zhang et al. (EMNLP 2026) links exclusively to `https://aclanthology.org/2026.emnlp-main.1838/` (no unverified DOI hyperlink).
  - Note: Local audit verified URL presence and target strings on disk; live HTTP status checks of external publisher domains were **not** executed in this pass.
- **Stale Name Audit (`grep -rn "polyweave-blt" --exclude-dir=.git --exclude-dir=build .`):** `NONE`.
- **GitHub Pages Deployment Workflow:** `.github/workflows/pages.yml` was left unmodified.

---

## 9. Remaining Limitations (Executed vs. Documented Future Research)

- **Executed & Verified:** Bibliographic correction, 31/31 CPU software-integrity tests, 24-record provisional seed validation, pair-level fail-closed `L_content` gating, 9-page IEEE PDF compilation, and local website/metadata consistency audit.
- **Documented Future Research (Not Executed):**
  - Independent native-speaker authoring, dual annotation, and adjudication for Experiment B (`0/24` records and `0/12` pairs are currently ground-truth eligible).
  - Official BLT integration and Experiment A structural stress testing.
  - Compute-matched training of Conditions C1–C6 and Ablations A–F (Experiment C).
  - Fail-closed causal interchange validation with matched controls and blinded native grading (Experiment D).
  - Live HTTP check of external publisher links (only local URL string and relative file-path audits were run in this pass).
