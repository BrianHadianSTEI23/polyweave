# Outputs Directory

**Current Status:** No model-level training runs, representation probes, or causal patching experiments have been executed yet.

This directory stores machine-generated summaries produced by repository scripts (such as `scripts/summarize_dataset.py` and `scripts/validate_dataset.py`) as well as future experimental outputs once model training and evaluation phases begin.

## Epistemic Policy

All outputs saved here must explicitly declare their provenance and validation status:

1. **Infrastructure verification outputs** (dataset validation reports, UTF-8 alignment summaries, zero-leakage split manifests) verify software and data invariants only — they are **not** evidence for or against any architectural hypothesis (`H1`–`H4`).
2. **Provisional seed summaries** reflect unvalidated synthetic/provisional seed examples (`native_review_status: synthetic_provisional`), not human-adjudicated linguistic ground truth.
3. **Future model-level results** (Experiments A–D) must separate exploratory diagnostics, provisional heuristic evaluations, and human-adjudicated ground-truth evaluations.
