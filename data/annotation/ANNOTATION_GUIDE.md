# Researcher Annotation Guide — PolyWeave BLT-1B Pilot (`E1`)

This guide explains how to complete [`researcher_annotation_template.csv`](researcher_annotation_template.csv) for the 12 Indonesian–English pairs (24 utterances) derived from `data/seed/id_en_pragmatic_seed.jsonl`.

---

## 1. Provenance Distinction (Read Before Annotating)

PolyWeave maintains a strict three-tier provenance hierarchy:

| Tier | `native_review_status` | Eligibility Gate | Permitted Role |
| :--- | :--- | :--- | :--- |
| **Synthetic provisional** | `synthetic_provisional` | None (excluded from all alignment) | Software/pipeline testing & Stage A unlabeled inference diagnostics only. |
| **Researcher-annotated pilot** *(this file)* | `human_reviewed_single` | `get_researcher_pilot_alignment_pairs()` | Bounded pilot (`E1`) working reference labels. **Never** claimed as independently adjudicated ground truth. |
| **Independently adjudicated** | `independently_adjudicated` | `get_eligible_alignment_pairs()` *(unchanged)* | Canonical ground truth for confirmatory Experiments B/C/D ($\ge 2$ independent native annotators + adjudication). |

- Completing this CSV preserves `data/seed/id_en_pragmatic_seed.jsonl` completely untouched.
- If you revise an Indonesian or English utterance using `id_corrected_text` / `en_corrected_text`, the importer retains the original seed text in provenance metadata (`original_seed_text`) and stores the revised text separately in `data/annotation/researcher_annotated_pilot.jsonl`.
- **Do not force every pair to be `exact`.** Pairs marked `partial` or `non_equivalent` are retained in the pilot dataset for pragmatic analysis and automatically excluded from exact propositional alignment training.

---

## 2. Column-by-Column Schema Reference

The first 12 columns (`pair_id` through `en_original_text`) are read-only anchor columns from the seed dataset — **do not edit them**.

| Column | Required? | Allowed Values / Format | Meaning |
| :--- | :---: | :--- | :--- |
| `pair_propositional_equivalence` | Yes | `exact`, `partial`, `non_equivalent`, `uncertain` | Whether the Indonesian and English utterances express the same underlying proposition (`proposition_id`). Only `exact` enters propositional alignment in E1. |
| `id_text_acceptability` / `en_text_acceptability` | Yes | `acceptable`, `needs_revision`, `unacceptable` | Native naturalness & grammatical acceptability of the original seed text. If `needs_revision`, you **must** supply corrected text. |
| `id_corrected_text` / `en_corrected_text` | Optional (required if `needs_revision`) | UTF-8 string (leave blank to keep original) | Optional revised utterance. Original seed text is always preserved in provenance metadata. |
| `id_speech_act_preservation` / `en_speech_act_preservation` | Yes | `preserved`, `shifted`, `lost` | Whether the utterance actually performs `target_speech_act` (`request`, `refusal`, `apology`, `disagreement`). |
| `id_naturalness_1_to_5` / `en_naturalness_1_to_5` | Yes | Integer `1`–`5` | `1` = unnatural/translationese; `3` = understandable but stiff; `5` = fully natural native expression. |
| `id_pragmatic_appropriateness_1_to_5` / `en_pragmatic_appropriateness_1_to_5` | Yes | Integer `1`–`5` | Appropriateness for `target_register`, `target_social_relationship`, `target_imposition`, and `target_context`. |
| `id_directness` / `en_directness` | Yes | `direct`, `conventionally_indirect`, `non_conventionally_indirect` | Pragmatic realization strategy (CCSARP scale). |
| `id_register` / `en_register` | Yes | `casual`, `neutral`, `formal` | Observed register of the utterance (may match or differ from `target_register`). |
| `id_social_relationship` / `en_social_relationship` | Yes | `peer`, `superior`, `unfamiliar` | Best-fit addressee relationship signaled by the utterance's address terms, tone, and mitigation. |
| `annotation_confidence_1_to_5` | Yes | Integer `1`–`5` | `1` = low confidence / ambiguous; `5` = high confidence. |
| `id_optional_marker_spans_json` / `en_optional_marker_spans_json` | Optional | Blank, OR JSON list of `{"label": "...", "text": "..."}` (or full offset objects) | Optional pragmatic/grammatical marker spans. Leave blank to reuse verified seed spans (or auto-realign if text was revised). |
| `notes` | Optional | Free text | Any sociolinguistic notes, regional register remarks, or revision rationale. |

---

## 3. Worked Examples

### Example 1 — `exact` Propositional Equivalent (Eligible for E1 Propositional Alignment)
- **ID:** *"Mohon maaf sekali, Bapak — untuk akhir pekan ini saya belum bisa mengambil tugas tambahan karena ada agenda keluarga yang tidak dapat ditinggalkan."*
- **EN:** *"I’m really sorry, but I won’t be able to take on the extra assignment this weekend due to a prior family commitment."*
- **How to annotate:**
  - `pair_propositional_equivalence`: `exact` — both decline the extra weekend assignment citing a prior family commitment, even though Indonesian uses honorific *Bapak* and mitigated *belum bisa* (`conventionally_indirect`) while English uses explicit *"won’t be able"* (`direct`).
  - `id_directness`: `conventionally_indirect`, `en_directness`: `direct`.
  - `id_register`: `formal`, `en_register`: `formal`; `id_social_relationship`: `superior`, `en_social_relationship`: `superior`.
  - **Result:** Admitted by `get_researcher_pilot_alignment_pairs()` (and excluded from canonical `get_eligible_alignment_pairs()` because `human_reviewed_single` ≠ `independently_adjudicated`).

### Example 2 — `partial` Propositional Equivalent (Kept for Pragmatics, Excluded from Alignment)
- **ID:** *"Maaf ya, kalau minggu ini kayaknya aku agak susah bantu tugas tambahannya."* *(hedges difficulty without an explicit refusal)*
- **EN:** *"Sorry, I cannot take on the extra assignment this weekend."* *(explicit refusal with specific weekend timeframe)*
- **How to annotate:**
  - `pair_propositional_equivalence`: `partial` — topic matches, but obligation strength (soft hesitation vs. firm refusal) and timeframe (*minggu ini* vs. *this weekend*) drift.
  - `id_speech_act_preservation`: `shifted` (if target was `refusal`), `en_speech_act_preservation`: `preserved`.
  - **Result:** Retained in `researcher_annotated_pilot.jsonl` for pragmatic analysis, automatically **excluded** from `get_researcher_pilot_alignment_pairs()`.

### Example 3 — `non_equivalent` Pair (Kept for Pragmatics, Excluded from Alignment)
- **ID:** *"Terima kasih atas undangannya, insyaallah saya usahakan datang setelah pukul delapan."* *(tentative acceptance)*
- **EN:** *"Thanks for the invite, but I won’t be able to make it tonight."* *(refusal)*
- **How to annotate:**
  - `pair_propositional_equivalence`: `non_equivalent` — opposing commitments.
  - `id_speech_act_preservation`: `lost` (if target was `refusal`), `en_speech_act_preservation`: `preserved`.
  - **Result:** Retained for pragmatic error analysis, automatically **excluded** from `get_researcher_pilot_alignment_pairs()`.

---

## 4. Import & Run Command (After You Complete the CSV)

Once you save your completed `data/annotation/researcher_annotation_template.csv`, run:

```bash
python3 scripts/run_blt1b_pilot.py --stage all --annotation-csv data/annotation/researcher_annotation_template.csv
```

Or to validate and import annotations alone first:

```bash
python3 scripts/import_researcher_annotations.py --csv data/annotation/researcher_annotation_template.csv
```
