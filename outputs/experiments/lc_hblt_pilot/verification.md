# Experiment E2 Final Consistency & Verification Record

**Date:** `2026-12-13`  
**Starting Commit:** `efce0b770c30d6f8414eedffe7cafdbd1d5a7902`  
**Scope:** Final documentation, H1 calibration interpretation, `max_patch_bytes` UTF-8 boundary clarification, IEEE PDF rebuild, and GitHub Pages consistency pass (no model retraining, no BLT-1B rerun, no dataset modifications).

---

## 1. Automated Test Suite

- **Command:**
  ```bash
  /home/brian-hadian/.cache/polyweave_blt/.venv/bin/python -m pytest -q
  ```
- **Observed Output:**
  ```text
  .....................................................                    [100%]
  53 passed, 1 warning in 27.18s
  ```
- **Summary:** `53 passed`, `0 failed`, `0 skipped`, exit code `0` (`Python 3.13.18`, `pytest 9.2.0`; 1 upstream `pynvml` `FutureWarning` from PyTorch CUDA init).

---

## 2. Dataset & Split Validation

- **Command:**
  ```bash
  python3 scripts/validate_dataset.py --check-splits
  ```
- **Observed Output:**
  ```json
  {
    "valid": true,
    "record_count": 24,
    "error_count": 0,
    "warning_count": 1,
    "errors": [],
    "warnings": [
      "24/24 records are provisional (synthetic_provisional or machine_candidate) and NOT independently validated ground truth."
    ],
    "dataset": "/home/brian-hadian/vs-code-data/Python/polyweave/data/seed/id_en_pragmatic_seed.jsonl",
    "splits_checked": true
  }
  ```
- **Exit Code:** `0`.

---

## 3. Cross-Document Consistency, Link, & PDF Checks

- **Cross-Document Metric Audit (`experiment_results.json` → `research_report.md` → `paper/sections/04_experiments_dataset.tex` → `index.html`):** `CROSS_DOC_METRIC_CONSISTENCY_OK` (`8` core metrics verified identically across all four artifacts).
- **Stale Research-Status Claim Audit (`README.md`, `docs/hypotheses.md`, `docs/limitations.md`, `docs/experimental_protocol.md`, `index.html`):** `NO_STALE_STATUS_CLAIMS_OK`.
- **HTML Relative Link Check (`index.html`):** `HTML_LINKS_OK: 25 relative links checked, 0 broken`.
- **IEEE Paper PDF Build (`paper/build/paper.pdf`):** Compiled cleanly via `pdflatex` + `bibtex` (`CLEAN_LATEX_BUILD_OK`, `11` pages, `477,990` bytes, zero undefined references or citations).

---

## 4. Preserved Raw Experiment & Dataset Artifact Checksums (SHA-256)

| File | SHA-256 (Verified Unchanged) |
| :--- | :--- |
| `outputs/experiments/blt1b_pilot/extracted_representations.npz` | `753cb7d5165114c1e3f37b8bd78b15ea7cf2d209ca10ae5f8769b9838f22f634` |
| `outputs/experiments/blt1b_pilot/inference_benchmark.json` | `b0e86164a7b07403653215601d55847ea2f4dbccd4a4af842d58ccfa8189dc0a` |
| `outputs/experiments/blt1b_pilot/experiment_results.json` | `b7e9b534c09391a1b781db6b66b7a635f016cfba710ed953fc1580063d4c035f` |
| `outputs/experiments/lc_hblt_pilot/experiment_results.json` | `cce32bd1710fdca364af584c2f7991d0da860e4bf8ada5e68b4e06d4ea9ea252` |
| `data/seed/id_en_pragmatic_seed.jsonl` | `f10c8029e6da415a414f78e8b92ac3aa57e9fa3b61202872ba717a1673281842` |
| `data/annotation/researcher_annotated_pilot.jsonl` | `2e093a2c5315db66c26bfc0ba3c6058d6255058952f932b6dcf3b6db6656a875` |
