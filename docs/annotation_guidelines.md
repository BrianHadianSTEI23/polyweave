# Annotation and Adjudication Guidelines (Experiment B)

**Purpose:** Define the rigorous human annotation workflow required before any Indonesian–English candidate pair in PolyWeave can be promoted from `synthetic_provisional` or `machine_candidate` to `independently_adjudicated` ground truth.

---

## 1. Core Principle: Communicative Equivalence Over Literal Translation

Annotators must **never** grade Indonesian and English realizations by word-for-word translation fidelity. Two utterances are propositionally equivalent if they convey the same underlying communicative intent, event, or commitment (`proposition_id`) under the target social context—even when their surface realizations differ substantially in:

- Directness (e.g., an English peer saying *"I can't make it tonight"* vs. an Indonesian colleague saying *"Mohon maaf, sepertinya saya belum bisa hadir malam ini"*),
- Address terms and honorifics (*Bapak/Ibu*, *Pak/Bu*, *Kak*, *Mas/Mba* vs. first-name or zero-title English),
- External mitigating moves (apologetic prefaces, softening particles *sih*, *ya*, *dong*, *kok*, preparatory grounders), and
- Syntactic framing (passive/impersonal framing vs. agentive framing).

---

## 2. Provenance Lifecycle and Promotion Rules

| Tier (`native_review_status`) | Allowed Usage | Prohibited Usage |
| :--- | :--- | :--- |
| `synthetic_provisional` | Pipeline, schema, UTF-8 alignment, and split unit testing | Empirical claims, model alignment supervision ($L_{\mathrm{content}}$) |
| `machine_candidate` | Candidate generation for human review only | Ground truth evaluation, unsupervised alignment claims |
| `human_reviewed_single` | Pilot error analysis with explicit single-annotator caveat | Confirmatory evaluation or headline benchmark tables |
| `independently_adjudicated` | Confirmatory Experiment B/C/D evaluation and gated $L_{\mathrm{content}}$ training splits | Never mix scenarios across train/val/test |

Promotion to `independently_adjudicated` requires:
1. At least **two independent native speakers** (bilingual `id`–`en` proficiency, with native competence in the evaluated target language) completing `data/annotations/pragmatic_annotation_template.csv` **blinded to each other's scores** and blinded to model identity (when scoring model outputs).
2. Automated schema validation of submitted CSVs (no missing fields, valid ranges, valid enums).
3. Inter-annotator agreement computation (Krippendorff's $\alpha$ for ordinal ratings and Cohen's/Fleiss' $\kappa$ for categorical labels), reported transparently alongside raw disagreement counts.
4. Independent adjudication of every disagreement using `data/annotations/adjudication_template.csv`, recording the explicit rationale for the final label.

---

## 3. Annotation Rubric

Annotators evaluate each `(scenario_id, pair_id, record_id)` on eight mandatory dimensions:

1. **Propositional Equivalence (`propositional_equivalence`):**
   - `exact`: Both utterances convey the same core proposition, commitment, and conditions without adding or dropping load-bearing facts.
   - `partial`: Core topic matches, but a scope modifier, obligation, or condition drifts.
   - `non_equivalent`: Utterances convey different propositions or contradictory commitments.
2. **Speech-Act Preservation (`speech_act_preservation`):**
   - `preserved`: Realizes the intended speech act (`request`, `refusal`, `apology`, `disagreement`).
   - `shifted`: Softens or hardens into a different act (e.g., a refusal becomes an ambiguous deferral or weak agreement).
   - `lost`: Intended speech act is absent.
3. **Naturalness (`naturalness`, 1–5):**
   - `1` Unnatural / machine-like translationese; `3` Understandable but slightly stiff; `5` Fully natural native utterance.
4. **Pragmatic Appropriateness (`pragmatic_appropriateness`, 1–5):**
   - `1` Socially inappropriate (e.g., blunt or disrespectful to a superior, or bizarrely hyper-formal to a close peer); `3` Acceptable with minor register friction; `5` Contextually spot-on for the specified `register`, `social_relationship`, `imposition`, and `context`.
5. **Directness (`directness`):**
   - `direct`: Explicit imperative, blunt negation, or unmitigated performative.
   - `conventionally_indirect`: Querying ability/willingness, standard modal softeners (*could you*, *bisakah*, *mohon*), or polite refusal formulas.
   - `non_conventionally_indirect`: Hints, contextual excuses, or implicatures requiring pragmatic inference.
6. **Register Verification (`register_verified`):** Annotator's independent classification (`casual`, `neutral`, `formal`).
7. **Social Relationship Fit (`social_relationship_verified`):** Annotator's independent judgment of best-fit addressee relationship (`peer`, `superior`, `unfamiliar`).
8. **Annotation Confidence (`annotation_confidence`, 1–5):** `1` Very uncertain / ambiguous context; `5` High confidence.

---

## 4. Handling Dialectal and Regional Variation

Indonesian is spoken across diverse regional and sociolinguistic communities (e.g., Jakarta colloquial *gue/lo*, standard formal *Bahasa Indonesia*, Javanese-influenced politeness norms, Malay/regional varieties), and English varies across US, UK, Singaporean, Australian, and international workplace registers. Annotators must **not** penalize an utterance solely for regional register preference if it is pragmatically appropriate within the scenario's context; regional notes should be logged in the free-text `notes` column of the annotation sheet.
