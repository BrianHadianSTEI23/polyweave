# Research Questions and Falsifiable Hypotheses

**Research Status:** Three bounded, strictly separated empirical pilots—**E1** (frozen official Meta `facebook/blt-1b` linear probes), **E2** (`38,128`-parameter from-scratch LC-HBLT CPU proof-of-concept), and **E3** (pretrained official `facebook/blt-1b` + trainable `168K–188K` EMA LC-HBLT sidecar with verified `Δbpb = 0`)—have been executed on 24 single-researcher annotated utterances (`human_reviewed_single`; 9 exact pairs across 5 propositions; `0` independently adjudicated pairs). **Full-scale Experiments A, C, and D and independent multi-annotator adjudication remain pending; none of `H1`–`H4` is claimed to be conclusively confirmed.**

## Central Research Hypothesis

> **Multilingual language models should not necessarily force all equivalent communicative content into a completely shared representation. They should share genuinely transferable information while retaining language- and context-conditioned information needed to represent pragmatic and sociolinguistic distinctions.**

When two languages—such as Indonesian (`id`) and English (`en`)—realize approximately equivalent underlying propositions, their surface forms can diverge systematically in:

- Morphology (e.g., Indonesian affixation and reduplication vs. English inflection and analytic phrasing),
- Syntax and argument ordering,
- Register (casual, neutral, formal),
- Directness and mitigation strategies,
- Honorifics and address terms (e.g., *Bapak/Ibu*, *Kak*, *Anda*, *kamu* vs. register-neutral English *you*),
- Politeness conventions and face-management norms,
- Social relationships (peer, superior, unfamiliar person), and
- Institutional, professional, and personal conversational context.

A literal translation often preserves lexical surface overlap while failing pragmatic naturalness or sociolinguistic appropriateness. Conversely, assuming that *all* linguistic information is language-specific sacrifices genuine cross-lingual generalization on shared propositional content and byte-level structure. PolyWeave therefore treats the boundary between **shared** and **language-/context-specific** representations as an empirical question rather than a fixed axiom.

---

## Primary Research Questions

1. **RQ1 (Predictability vs. Linguistic Abstraction):** To what extent does entropy-based dynamic byte patching in BLT allocate computation in ways that diverge from structural linguistic importance (morphological boundaries, negation scope, and long-range syntactic dependencies)?
2. **RQ2 (Pragmatic Divergence and Negative Transfer):** When Indonesian and English realize equivalent propositions under controlled register, relationship, and imposition settings, does forcing fully shared multilingual representations induce measurable negative transfer or pragmatic flattening?
3. **RQ3 (Selective Representation Sharing):** Under matched parameter, training-byte, and FLOP budgets, does separating shared byte embeddings and selectively aligned propositional latents from language-conditioned local encoders and context-conditioned pragmatic latents outperform both fully shared and fully independent baselines?
4. **RQ4 (Hierarchical Predictive Learning):** Does adding H-JEPA-inspired multi-scale latent prediction over a language-conditioned BLT improve compositional and long-range linguistic generalization beyond a flat language-conditioned BLT?

---

## Formal Hypotheses (Falsifiable)

### H1 — Predictability–Abstraction Mismatch

- **Statement:** Entropy-based dynamic patching may fail to allocate computation proportionally to the linguistic importance of low-entropy structures (such as closed-class negation markers, agreement morphemes, or subtle register particles) or their contribution to long-range syntactic and compositional dependencies.
- **Operational Predictions (Experiment A):**
  - Low-entropy function markers and morphological affixes that govern long-range dependencies will frequently be absorbed into longer patches rather than triggering patch boundaries.
  - Under controlled structural depth and dependency distance sweeps, patch density near causally load-bearing grammatical markers will correlate weakly—or inversely—with accuracy degradation on nested dependencies and negation scope.
- **Falsification Criteria:** H1 is falsified if, across controlled training-data, model-size, and optimization sweeps, entropy-based patching consistently allocates sufficient capacity to low-entropy grammatical markers such that performance on long-range dependencies, negation scope, and nested structures matches or exceeds fixed-granularity or linguistically aligned patching baselines under matched FLOPs.
- **Confound Guard:** Observed failures must not be attributed to patching architecture without controlling for training corpus distribution, parameter scale, optimization schedule, and total compute allocation.

### H2 — Pragmatic Divergence and Negative Transfer

- **Statement:** Equivalent communicative propositions can require systematically different pragmatic realizations across languages and social contexts. Fully shared multilingual representations may consequently exhibit negative transfer, erasing or distorting register, directness, honorific, and politeness distinctions.
- **Operational Predictions (Experiments B & C):**
  - On human-adjudicated Indonesian–English pragmatic pairs (Experiment B), acceptable realizations for identical propositions will diverge systematically in directness, external mitigation, and honorific framing across social-relationship and imposition axes.
  - A fully shared multilingual BLT (Experiment C, Baseline 1) will exhibit lower pragmatic appropriateness and register accuracy—or higher negative transfer relative to matched monolingual models—than models that retain dedicated language- and context-conditioned capacity.
- **Falsification Criteria:** H2 is falsified if a capacity-matched, fully shared multilingual BLT achieves parity with or exceeds language-conditioned and independent monolingual models on human-adjudicated pragmatic appropriateness, register accuracy, and speech-act preservation across both Indonesian and English without exhibiting degradation on language-specific pragmatic norms.

### H3 — Selective Representation Sharing

- **Statement:** Combining shared low-level byte primitives with language-conditioned local encoders/patchers and factorized higher-level representations ($[z_{\mathrm{shared}}^{(1)}, z_{\mathrm{specific}, l}^{(1)}]$ and $[z_{\mathrm{proposition}}^{(2)}, z_{\mathrm{pragmatic}, l, c}^{(2)}]$) may preserve cross-lingual propositional transfer while retaining language- and context-specific linguistic and pragmatic fidelity.
- **Operational Predictions (Experiments C & D):**
  - Under matched parameters, training bytes, and FLOPs, selective sharing will improve the Pareto frontier of cross-lingual propositional preservation versus language-specific pragmatic appropriateness relative to both fully shared BLT and independently trained monolingual BLTs.
  - Under controlled causal interventions (Experiment D), perturbing $z_{\mathrm{pragmatic}, l, c}^{(2)}$ will alter register/politeness realization while leaving propositional identity intact above off-target control baselines, whereas perturbing $z_{\mathrm{proposition}}^{(2)}$ will alter propositional content across languages.
- **Falsification Criteria:** H3 is falsified if (a) selective sharing yields no Pareto improvement over a simple language-ID-conditioned shared BLT or independent monolingual models at matched compute, or (b) causal patching fails to demonstrate dissociable, above-control effects for $z_{\mathrm{proposition}}^{(2)}$ versus $z_{\mathrm{pragmatic}, l, c}^{(2)}$.

### H4 — Hierarchical Predictive Advantage

- **Statement:** Multi-scale latent predictive objectives inspired by H-JEPA may improve compositional and longer-range linguistic generalization compared with a flat language-conditioned BLT trained solely with autoregressive next-byte prediction.
- **Operational Predictions (Experiments A & C, Ablation D):**
  - Removing $L_{\mathrm{hierarchical}}$ (Ablation D) while holding architecture capacity and conditioning constant will degrade performance on long-range syntactic dependencies, nested compositionality, and discourse-level speech-act/register coherence.
- **Falsification Criteria:** H4 is falsified if a flat language-conditioned BLT matched in parameters and training FLOPs matches or exceeds LC-HBLT on long-range structural stress tests and discourse coherence benchmarks, or if hierarchical latent prediction collapses or degrades next-byte modeling efficiency (`bpb`) without compensating compositional gains.

---

## Epistemic Status Summary (Post E1, E2 & E3 Bounded Pilots)

| Hypothesis | Current Status (E1, E2 & E3, `n=24`, `human_reviewed_single`) | Full-Scale Tests Pending | Primary Confounds to Control |
| :--- | :--- | :--- | :--- |
| **H1** Predictability–abstraction mismatch | **Diagnostic asymmetry observed & E2 calibration mechanism shown; core predictability–abstraction mismatch remains unvalidated pending Exp. A.** *(E1/E3 native `facebook/blt-entropy`: `73.75` ID vs. `28.42` EN patches, `72.2%` 1-byte ID vs. `31.7%` EN, `1.558` vs. `3.642` B/patch; E2 bigram proxy shifts B/patch gap `0.623 → 0.247` via per-language quantiles; E3 preserves native patching unmodified at `Δbpb = 0`.)* | Experiment A (structural/morphological boundary stress testing) | Data scale, optimization, FLOPs allocation, quantile-normalization artifact |
| **H2** Pragmatic divergence & negative transfer | **Not supported at pilot scale (`n=24`):** While E1 pooled `C0` dropped on register (`0.417`), both E2 (`ByteFlat` `0.500` > `LC-HBLT` `0.375`) and E3 (`D_BLT_LC_H_SharedOnly` register Macro-F1 `0.729` > `C_BLT_LC_H` `0.570`; directness `0.750` > `0.657`) show cross-lingual pooling outperforms separate per-language heads when labeled pragmatic data are scarce. | Independent multi-annotator Exp. B & scale-matched Exp. C | Translationese bias, tiny sample (`10` utt./lang/fold), missing external context metadata |
| **H3** Selective representation sharing | **Not supported in E3 at `n=24` (inconclusive overall):** E2 `LC-HBLT` beat `ByteFlat` on retrieval (`0.657` vs. `0.278`), but in E3 frozen BLT-1B (`1.000`) and shared-only `D` (`0.750`, register F1 `0.729`) outperform `C_BLT_LC_H` (`0.667`, F1 `0.570`); Exp. D unexecuted. | Scale-matched Exp. C & causal Exp. D | Small-sample sidecar overfitting, coverage asymmetry (`20/24` vs `24/24`), probe-only correlation fallacy |
| **H4** Hierarchical predictive advantage | **Preliminary positive ablation effect within trainable sidecars:** E2 beat `NoHier` on `bpb` in 5/6 folds but lost to `ByteFlat`; in E3, adding the stop-gradient EMA target encoder (`τ=0.99`) and causal predictors `P1, P2` (`C_BLT_LC_H` vs. `B_BLT_LC`) raises retrieval R@1 `0.333 → 0.556` and MRR `0.527 → 0.667` at `Δbpb = 0` and lowers held-out `P1/P2` loss, while `D` surpasses frozen BLT on register Macro-F1 (`0.729` vs. `0.553`). | Structural Exp. A & scale-matched Exp. C (Ablation D) | Representation collapse, auxiliary loss tuning, small-sample overfitting |
