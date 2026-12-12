# Experimental Protocol, Baselines, and Ablations

**Execution Status:**
- **Completed Bounded Pilots (`n = 24`, single-researcher `human_reviewed_single`, 6-fold LOSO, `0/12` independently adjudicated pairs):**
  - **Pilot E1:** Frozen official Meta `facebook/blt-1b` + `facebook/blt-entropy` inference on external Colab A100 (`26,441.55 MiB` VRAM) followed by local CPU proposition-level multi-positive alignment and pragmatic evaluation (`outputs/experiments/blt1b_pilot/research_report.md`).
  - **Pilot E2:** Minimal trainable `38,128`-parameter LC-HBLT CPU proof-of-concept compared against `ByteFlat` (`48,104` params), `LC-HBLT-SharedPatch`, and `LC-HBLT-NoHier` across all four hypotheses (`outputs/experiments/lc_hblt_pilot/research_report.md`).
- **Still Pending (Full Four-Stage Program Below):** Independent multi-annotator adjudication (Experiment B), proper linguistic structural and patch-boundary stress testing (Experiment A), larger scale-matched controlled training (Experiment C), and causal interchange validation (Experiment D).

---

## 1. Overview of the Four-Stage Experimental Program

PolyWeave organizes empirical investigation into four sequential, falsifiable experimental stages:

1. **Experiment A — BLT Structural Stress Testing** (tests **H1** and provides structural baselines for **H4**).
2. **Experiment B — Cross-Lingual Pragmatic Divergence Evaluation** (tests **H2** and establishes human-adjudicated ground truth for **H3**).
3. **Experiment C — Selective Representation Sharing Comparison** (tests **H2**, **H3**, and **H4** under matched compute/parameter/byte budgets).
4. **Experiment D — Causal Validation via Controlled Interventions** (tests causal dissociability of $z_{\mathrm{proposition}}^{(2)}$ and $z_{\mathrm{pragmatic}, l, c}^{(2)}$ for **H3**).

---

## 2. Experiment A — BLT Structural Stress Testing

### Objective
Diagnose whether entropy-based dynamic patching allocates compute in ways that conflict with structural linguistic importance (**H1**), while separating genuine architectural limitations from data-scale, capacity, or optimization confounds.

### Linguistic Stress Dimensions
1. **Morphological composition:** Productive affixation, circumfixes, and reduplication in Indonesian (e.g., *me-N-...-kan*, *di-...-i*, *ber-*, partial/full reduplication) and derivational/inflectional morphology in English.
2. **Long-range syntactic dependencies:** Subject–verb / predicate–argument dependencies across intervening relative clauses of increasing byte and word distance.
3. **Negation and grammatical scope:** Polarity reversal and scope-bearing markers (*tidak*, *bukan*, *belum*, *jangan* vs. *not*, *never*, *neither...nor*) that have low local surface entropy yet invert sentence-level truth conditions.
4. **Compositional generalization:** Novel combinations of known predicates, arguments, and modifiers held out by compositional structure.
5. **Nested grammatical structures:** Center-embedded clauses of controlled depth ($d \in \{1, 2, 3, 4\}$).
6. **Cross-lingual generalization:** Structural transfer between matched Indonesian and English syntactic templates.
7. **Patch density vs. linguistic/causal importance:** Direct measurement of whether patch boundaries and compute density align with causally load-bearing morphemes/markers.

### Measurements
- Bits per byte (`bpb`),
- Contrastive sequence likelihood (minimal-pair log-likelihood gap between grammatical/scoped targets and matched foils),
- Accuracy vs. structural depth,
- Accuracy vs. dependency distance (in both bytes and words),
- Patch boundary characteristics (mean patch length, boundary alignment rate with morpheme/word/negation-marker byte spans, entropy distribution by part-of-speech),
- Layerwise representation accessibility (scenario-grouped linear/nonlinear probes across Local Encoder, Global Transformer, and Local Decoder layers),
- Cross-lingual structural transfer gap.

### Confound Control Rule
No failure on Experiment A may be interpreted as an inherent BLT architectural limitation without stratified sweeps across training corpus size, model parameter count, optimization hyperparameters, and matched FLOPs budgets (comparing entropy patching against fixed-patch and byte-level controls).

---

## 3. Experiment B — Cross-Lingual Pragmatic Divergence

### Objective
Replace naive representation-collapse diagnostics with a controlled Indonesian–English pragmatic evaluation testing **H2**: whether equivalent communicative propositions require systematically distinct language- and context-specific pragmatic realizations.

### Factorial Design Axes
| Dimension | Controlled Levels |
| :--- | :--- |
| **Language** | `id` (Indonesian), `en` (English) |
| **Register** | `casual`, `neutral`, `formal` |
| **Social Relationship** | `peer`, `superior`, `unfamiliar` |
| **Speech Act** | `request`, `refusal`, `apology`, `disagreement` |
| **Imposition** | `low`, `medium`, `high` |
| **Context** | `professional`, `personal`, `institutional` |

### Construction and Ground-Truth Policy
- Each scenario specifies an underlying communicative proposition (`proposition_id`) and social setting, paired with **multiple acceptable language-specific realizations** rather than a single literal translation.
- **Literal translation is explicitly rejected as sole ground truth.**
- **Required Annotation Fields:**
  - `propositional_equivalence` (exact / partial / non-equivalent),
  - `speech_act_preservation` (preserved / shifted / lost),
  - `naturalness` (1–5 native fluency scale),
  - `pragmatic_appropriateness` (1–5 context-fit scale),
  - `directness` (`direct`, `conventionally_indirect`, `non_conventionally_indirect`),
  - `register` (`casual`, `neutral`, `formal`),
  - `social_relationship` (`peer`, `superior`, `unfamiliar`),
  - `annotation_confidence` (1–5).
- **Provenance Tiers (strictly separated in schema & validation):**
  1. `synthetic_provisional` (author-created pipeline seeds — current state of `data/seed/id_en_pragmatic_seed.jsonl`),
  2. `machine_candidate` (model-drafted candidates, never ground truth),
  3. `human_reviewed_single` (single native-speaker review),
  4. `independently_adjudicated` ($\ge 2$ independent native speakers with documented adjudication — mandatory before treating any example as ground truth or training supervision for $L_{\mathrm{content}}$).
- **Leakage Prevention:** All train/validation/test splits are grouped strictly by `scenario_id` (preserving `pair_id` cohesion), verified by automated unit tests (`tests/test_splitting.py`).

---

## 4. Experiment C — Selective Representation Sharing

### Objective
Test **H2**, **H3**, and **H4** by comparing six systematically structured architectural variants under matched resource budgets.

### Six Model Conditions
1. **C1 — Fully shared multilingual BLT:** Standard shared byte embeddings, shared Local Encoder/patcher, shared Global Transformer, shared Local Decoder, trained jointly on `id` + `en`.
2. **C2 — Shared BLT with language identifiers:** Same as C1 with explicit language ID conditioning (`l`).
3. **C3 — Shared byte embeddings + language-conditioned local adapters and patchers:** Adds Level-0 language-conditioned local adapters and language-conditioned entropy patching, without higher-level factorization or hierarchical prediction.
4. **C4 — Independently trained language-specific BLTs:** Separate monolingual Indonesian BLT and English BLT (matched per-language training bytes and total/per-language compute controls).
5. **C5 — Language-conditioned BLT with hierarchical latent prediction:** Adds $L_{\mathrm{hierarchical}}$ (flat unfactorized higher latents) to test **H4** independently of selective factorization.
6. **C6 — Complete LC-HBLT:** Shared byte embeddings + Level-0 language-conditioned local adapters/patchers + Level-1/Level-2 factorized latents + $L_{\mathrm{hierarchical}}$ + selective $L_{\mathrm{content}}$ on validated propositional pairs + pragmatic context conditioning.

### Resource Matching Protocol
Where practical, all compared models match:
- Total active parameter count (and report both total and per-language active parameters when comparing against C4),
- Exact training byte count per language (`id` and `en`),
- Total training FLOPs budget (accounting for patch-length differences and auxiliary predictor passes).

### Evaluation Metrics
- **Propositional preservation:** Accuracy / human-adjudicated equivalence when transferring or paraphrasing content across `id` $\leftrightarrow$ `en`.
- **Pragmatic appropriateness:** Human-adjudicated appropriateness scores (with explicit separation from any provisional automatic proxy metrics).
- **Register accuracy:** Macro-F1 / balanced accuracy on target register realization and classification.
- **Speech-act preservation:** Exact preservation of intended speech act (`request`, `refusal`, `apology`, `disagreement`) without inappropriate drift (e.g., turning a polite refusal into compliance or rudeness).
- **Cross-lingual transfer:** Zero-shot and few-shot transfer performance on held-out scenarios across `id` $\leftrightarrow$ `en`.
- **Negative transfer:** Performance delta of each multilingual model relative to compute-matched monolingual C4 baselines on language-specific `bpb` and pragmatic fidelity.
- **Data and compute efficiency:** Performance per training byte and per FLOP across scaling points.

---

## 5. Experiment D — Causal Validation

### Objective
Verify whether the factorized latents ($z_{\mathrm{proposition}}^{(2)}$ and $z_{\mathrm{pragmatic}, l, c}^{(2)}$) exert dissociable *causal* influence on model outputs rather than merely supporting correlational decoding.

> **Epistemic Rule:** High linear probe accuracy on $z_{\mathrm{proposition}}^{(2)}$ or $z_{\mathrm{pragmatic}, l, c}^{(2)}$ **never** constitutes causal proof (Geiger et al., 2021; Zhang & Nanda, 2024). Causal claims require controlled interchange interventions with matched negative controls and off-target drift audits.

### Prerequisite Gates (Fail-Closed)
Experiment D is **blocked** until:
1. Trained LC-HBLT and baseline checkpoints exist from Experiment C,
2. Independently adjudicated Indonesian–English minimal pairs exist from Experiment B, and
3. Clean in-distribution behavioral baselines are verified so intervention deltas are interpretable.

### Planned Causal Interventions
1. **Proposition-Constant / Pragmatic-Shift Intervention:** Hold underlying proposition fixed; patch $z_{\mathrm{pragmatic}, l, c}^{(2)}$ from a different context $c'$ (e.g., `casual + peer` $\to$ `formal + superior`) and measure whether generated realization shifts register/politeness while preserving proposition.
2. **Language-Conditioned Shift / Shared-Content Hold:** Swap language conditioning $l \to l'$ while holding $z_{\mathrm{proposition}}^{(2)}$ fixed; measure whether output realizes the same proposition in the target language with appropriate target-language pragmatics.
3. **Propositional Interchange Patching:** Patch $z_{\mathrm{proposition}}^{(2)}$ from scenario $A$ into scenario $B$ while holding $z_{\mathrm{pragmatic}, l, c}^{(2)}$ fixed; test whether propositional content changes while register/politeness framing remains stable.
4. **Matched Controls & Off-Target Checks:**
   - **Norm-matched random noise control** injected into the same subspace and layer,
   - **Orthogonal / non-target subspace control** (patching orthogonal directions or unrelated latent channels),
   - **Off-target propositional drift rate** during pragmatic patching (must remain near baseline),
   - **Off-target pragmatic drift rate** during propositional patching (must remain near baseline),
   - **Blinded human evaluation** of intervened generations before making confirmatory causal claims.

---

## 6. Baselines and Ablations Matrix

### External & Internal Baselines

| ID | Model / Baseline | Implementation / Evidence Status | Role in Comparison |
| :--- | :--- | :--- | :--- |
| **B1** | Original BLT (Pagnoni et al., ACL 2025) | Published reference; **not reproduced here** | Fully shared dynamic byte-patching reference |
| **B2** | Language-conditioned BLT (Lang-ID) | Planned controlled baseline (C2) | Tests whether simple language ID suffices |
| **B3** | BLT + Language-specific local adapters | Planned controlled baseline (C3) | Isolates Level-0 local adaptation |
| **B4** | Independent monolingual BLTs (`id`, `en`) | Planned controlled baseline (C4) | Upper bound against negative transfer; zero cross-lingual sharing |
| **B5** | H-Net (Hwang et al., ICLR 2026) | Published reference; **not reproduced here** | Multi-stage learned dynamic chunking neighbor |
| **B6** | HiLP-style hierarchical latent prediction (Shi et al., 2026) | Published reference; **not reproduced here** | Hierarchical latent prediction without byte/pragmatic factorization |

*Note on B5 (H-Net) and B6 (HiLP):* Published results from H-Net and HiLP must always be explicitly distinguished from controlled experiments reproduced within PolyWeave. Full training pipelines for H-Net and HiLP are **not** implemented in this repository.

### Controlled Ablations (Relative to Complete LC-HBLT)

| Ablation | Modification | Hypothesis / Mechanism Tested |
| :--- | :--- | :--- |
| **Ablation A** | Remove Level-0 language-specific local adapters | Tests whether shared byte embeddings require language-conditioned local interpretation (**H3**). |
| **Ablation B** | Remove higher-level language-specific components ($z_{\mathrm{specific}, l}^{(1)}$, $z_{\mathrm{pragmatic}, l, c}^{(2)}$) | Tests whether removing pragmatic/language-specific subspaces induces pragmatic flattening (**H2**, **H3**). |
| **Ablation C** | Remove selective proposition-level alignment ($\alpha = 0$) | Tests whether explicit $L_{\mathrm{content}}$ on validated pairs is needed for cross-lingual propositional transfer (**H3**). |
| **Ablation D** | Remove hierarchical predictive objectives ($L_{\mathrm{hierarchical}} = 0$) | Isolates multi-horizon predictive advantage over flat language-conditioned BLT (**H4**). |
| **Ablation E** | Shared 256-byte embeddings vs. independently parameterized per-language byte embeddings | Tests whether sharing raw byte primitives helps or hurts low-level representation efficiency (**H3**). |
| **Ablation F** | Language-ID-only conditioning ($l$) vs. rich context conditioning ($l, c$: register, relationship, domain) | Tests whether modeling register/social relationship beyond language ID prevents intra-lingual pragmatic conflation (**H2**, **H3**). |
