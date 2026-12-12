# PolyWeave Data Directory

This directory contains the provisional Indonesian–English pragmatic divergence seed dataset and blank human-annotation / adjudication templates for **Experiment B**.

## Directory Contents

- `seed/id_en_pragmatic_seed.jsonl`: A small, **provisional and unvalidated** seed corpus (24 records across 6 communicative scenarios, 12 Indonesian–English candidate pairs) spanning requests, refusals, apologies, and disagreements across casual, neutral, and formal registers and peer/superior/unfamiliar relationships. Includes deliberate multibyte UTF-8 characters (em-dashes `—`, curly quotes `“”`, ellipsis `…`, diacritics `é`, and Indonesian polite expressions) to exercise byte-offset alignment.
- `annotations/pragmatic_annotation_template.csv`: Blank worksheet template for independent native-speaker annotation of propositional equivalence, speech-act preservation, naturalness, pragmatic appropriateness, directness, register, social relationship, and confidence.
- `annotations/adjudication_template.csv`: Blank adjudication worksheet template for resolving inter-annotator disagreements before promoting any record to `independently_adjudicated`.

## Strict Epistemic Boundary

> **WARNING:** Every record in `seed/id_en_pragmatic_seed.jsonl` is marked `native_review_status: "synthetic_provisional"` and `equivalence_status: "candidate_propositional_equivalent"`. These examples are **not** independently validated human linguistic ground truth and must **never** be used to claim empirical confirmation of pragmatic divergence (`H2`) or selective alignment (`H3`) until independent native-speaker review and adjudication are completed.

## Provenance Tiers

Every dataset record tracks its provenance explicitly via `native_review_status`:

1. `synthetic_provisional` — Author-drafted structural seed examples for schema and pipeline testing.
2. `machine_candidate` — Model-drafted candidate realizations (never treated as ground truth without human review).
3. `human_reviewed_single` — Reviewed by a single qualified native speaker.
4. `independently_adjudicated` — Reviewed by at least two independent native speakers with documented disagreement adjudication (minimum threshold for ground-truth evaluation or selective alignment supervision).
