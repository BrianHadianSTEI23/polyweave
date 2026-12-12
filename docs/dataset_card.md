# Dataset Card: PolyWeave Indonesian–English Pragmatic Divergence Seed (`polyweave-id-en-pragmatics-seed`)

## 1. Dataset Summary

- **Name:** `polyweave-id-en-pragmatics-seed` (`v0.1.0-provisional`)
- **Location:** `data/seed/id_en_pragmatic_seed.jsonl`
- **Languages:** Indonesian (`id`) and English (`en`)
- **Size:** 24 provisional seed records across 6 distinct communicative scenarios (`SCN-001` through `SCN-006`) and 12 Indonesian–English candidate pairs (`PAIR-001` through `PAIR-012`), providing 2 register/relationship contrasts per scenario (or multiple acceptable realizations per scenario).
- **Status:** **PROVISIONAL / SYNTHETIC SEED ONLY — NOT INDEPENDENTLY VALIDATED.**

> **Mandatory Epistemic Warning:** No record in `v0.1.0-provisional` has undergone independent native-speaker annotation or adjudication (`native_review_status == "synthetic_provisional"` for all 24 records). This dataset exists strictly to validate the PolyWeave JSONL schema, UTF-8 byte-offset alignment (including multibyte characters), pair-integrity checks, and zero-leakage scenario-grouped splitting pipelines. It must **not** be reported as human-validated empirical evidence.

---

## 2. Intended Uses and Prohibited Uses

### Intended Uses
- Testing and validating `src/polyweave` data loading, schema enforcement, UTF-8 byte-span alignment, pair integrity, and zero-leakage scenario splitting.
- Serving as structural reference templates for recruiting and training native Indonesian and English pragmatic annotators in Experiment B.
- Demonstrating how equivalent communicative propositions can vary across Indonesian and English registers, social relationships, speech acts, and imposition levels without relying on literal translation.

### Out-of-Scope / Prohibited Uses
- Using `synthetic_provisional` records as ground truth for claiming confirmation of `H2` or `H3`.
- Training selective cross-lingual alignment ($L_{\mathrm{content}}$) on unvalidated or `machine_candidate` pairs.
- Treating Indonesian or English examples in this seed as exhaustive representations of Indonesian or Anglophone cultural norms (language $\neq$ culture).

---

## 3. Record Schema

Each line of the JSONL dataset is a UTF-8 encoded JSON object containing the following required fields:

| Field | Type | Description |
| :--- | :--- | :--- |
| `record_id` | `string` | Unique identifier for the record (e.g., `REC-001`). |
| `scenario_id` | `string` | Communicative scenario group ID (`SCN-001`..`SCN-006`); atomic unit of zero-leakage splitting. |
| `pair_id` | `string` | Cross-lingual candidate pair ID linking an `id` and `en` realization of the same proposition and social setting. |
| `language` | `string` | ISO 639-1 code (`id` or `en`). |
| `text` | `string` | Raw UTF-8 utterance text (may contain multibyte punctuation/diacritics). |
| `proposition_id` | `string` | Canonical identifier of the shared underlying proposition/event content. |
| `speech_act` | `string` | One of `request`, `refusal`, `apology`, `disagreement`. |
| `register` | `string` | One of `casual`, `neutral`, `formal`. |
| `social_relationship` | `string` | One of `peer`, `superior`, `unfamiliar`. |
| `imposition` | `string` | One of `low`, `medium`, `high`. |
| `context` | `string` | One of `professional`, `personal`, `institutional`. |
| `pragmatic_annotations` | `object` | Structured annotation bundle (`propositional_equivalence`, `speech_act_preservation`, `naturalness`, `pragmatic_appropriateness`, `directness`, `register_verified`, `social_relationship_verified`, `annotation_confidence`, `marker_spans`). |
| `equivalence_status` | `string` | One of `candidate_propositional_equivalent`, `verified_propositional_equivalent`, `partial_equivalent`, `non_equivalent`, `unverified`. |
| `native_review_status` | `string` | Provenance tier: `synthetic_provisional`, `machine_candidate`, `human_reviewed_single`, `independently_adjudicated`. |
| `source` | `string` | Provenance descriptor (e.g., `author_provisional_seed_v0.1`). |
| `license` | `string` | Explicit dataset license (`CC-BY-4.0`). |
| `split_group` | `string` | Grouping key for leakage-free splits (must equal or deterministically partition `scenario_id`). |

### UTF-8 Byte-Span Sub-Schema (`pragmatic_annotations.marker_spans`)

To support byte-level alignment with BLT/LC-HBLT patch boundaries, each record may include annotated pragmatic or grammatical marker spans:
- `label`: Span category (e.g., `honorific`, `mitigator`, `negation`, `politeness_marker`, `hedge`, `salutation`).
- `text`: Exact substring matching `text[char_start:char_end]`.
- `char_start`, `char_end`: Unicode code-point offsets (`0 <= char_start < char_end <= len(text)`).
- `byte_start`, `byte_end`: Exact UTF-8 byte offsets matching `text.encode("utf-8")[byte_start:byte_end].decode("utf-8") == span.text`.

---

## 4. Coverage and Leakage Controls

- **Speech Acts Covered:** `request`, `refusal`, `apology`, `disagreement`.
- **Registers Covered:** `casual`, `neutral`, `formal`.
- **Social Relationships Covered:** `peer`, `superior`, `unfamiliar`.
- **Contexts Covered:** `professional`, `personal`, `institutional`.
- **Multibyte UTF-8 Testing:** Seed records deliberately include multibyte UTF-8 characters (em-dash `—` 3 bytes, curly quotes `“`/`”` 3 bytes, ellipsis `…` 3 bytes, accented loanwords like `résumé`/`café` 2 bytes) alongside Indonesian honorifics and affixation so byte-vs-character offset divergence is tested directly.
- **Zero-Leakage Guarantee:** All records sharing a `scenario_id` (and therefore all records sharing any `pair_id` within that scenario) are assigned to the exact same split (`train`, `val`, or `test`) or cross-validation fold.

---

## 5. Privacy, Consent, and Licensing

- **No scraped private conversations:** All provisional seed records are newly authored, non-identifying, synthetic communicative templates.
- **License:** `CC-BY-4.0` for provisional seed records and annotation templates.
- **Future Human Collection:** Any future native-speaker authoring or annotation phase must obtain documented informed consent, fair annotator compensation, and institutional/ethical review where applicable (see `docs/ethics.md`).
