# Limitations and Threats to Validity

This document explicitly records what PolyWeave has **not** yet established and enumerates the principal threats to internal, construct, external, and statistical validity in the proposed research program.

---

## 1. Current Project Status Limitations

1. **Bounded small-scale pilots only (no full-scale validation):** Three bounded, strictly separated 6-fold LOSO pilots have been executed on 24 utterances: **E1** (frozen official Meta `facebook/blt-1b` linear probes), **E2** (`38,128`-parameter from-scratch LC-HBLT CPU proof-of-concept), and **E3** (pretrained official `facebook/blt-1b` + trainable `168K–188K` EMA LC-HBLT sidecar with verified `Δbpb = 0`). None of these pilots validates full-scale LC-HBLT; in E3, fitting `168K–188K` sidecar parameters on `7–8` training exact pairs per fold overfits relative to frozen BLT-1B retrieval, and full Experiments A, C, and D remain pending.
2. **No independent multi-annotator adjudication or external context yet:** `data/seed/id_en_pragmatic_seed.jsonl` remains `synthetic_provisional` (24 records), and `data/annotation/researcher_annotated_pilot.jsonl` contains single-researcher pilot labels (`native_review_status: human_reviewed_single`; 9 exact pairs across 5 propositions; `0/12` independently adjudicated pairs) with no external conversational history or speaker-context inputs (so E3 tests language-conditioned rather than full context-conditioned pragmatics). Statistical significance cannot be claimed from `n = 24`.
3. **Surprisal-proxy patching in E2 & frozen native patching in E3:** E2 uses a training-fold bigram byte-surprisal proxy (`ByteSurprisalPatcher`) with per-language 65th-percentile normalization (allowing up to `10` bytes on English under nominal `max_patch_bytes = 8` for UTF-8 safety), while E3 preserves `facebook/blt-entropy` unmodified; neither establishes whether modified patching improves morphological or syntactic alignment (Experiment A remains pending).
4. **Hardware and compute constraints:** Official `facebook/blt-1b` required `26,441.55 MiB` (E1) and `9,077.04 MiB` (E3) peak allocated VRAM on an external Colab A100, which does **not** establish compatibility with the measured local workstation (`12th Gen Intel(R) Core(TM) i5-12500H`, `7.48 GiB` RAM, `4 GiB` NVIDIA RTX 3050 Laptop GPU — distinct from the originally intended Intel Core Ultra 7 target). Full-scale Experiments A, C, and D require external multi-GPU compute.
5. **External baselines not reproduced:** Descriptions of H-Net, HiLP, and H-JEPA reflect their published papers/preprints. Official Meta `facebook/blt-1b` was executed frozen for E1 feature extraction only, not trained or fine-tuned.

---

## 2. Threats to Internal Validity

- **Confounding architectural effects with scale/optimization (H1, H4):** Observed deficits of entropy-based patching on long-range dependencies or negation scope could reflect insufficient training bytes, suboptimal learning-rate schedules, or small model depth rather than an inherent flaw in entropy patching. Matched compute/byte/parameter sweeps are mandatory before drawing architectural conclusions.
- **Representation collapse and shortcut leakage (H3, H4):** In factorized architectures ($[z_{\mathrm{proposition}}^{(2)}, z_{\mathrm{pragmatic}, l, c}^{(2)}]$), the model may ignore one subspace or encode language/pragmatic shortcuts inside $z_{\mathrm{proposition}}^{(2)}$. Soft decorrelation penalties do not guarantee causal disentanglement; Experiment D interchange interventions with off-target checks are required.
- **Auxiliary loss interference:** Adding $L_{\mathrm{hierarchical}}$, $L_{\mathrm{content}}$, and $L_{\mathrm{pragmatic}}$ changes gradient norms and effective training FLOPs. Poorly tuned weights ($\lambda_k, \alpha, \beta, \gamma$) could degrade next-byte likelihood (`bpb`) and falsely appear to refute H3/H4.

---

## 3. Threats to Construct Validity

- **Translationese and literal-translation bias (Experiment B):** If Indonesian–English pairs are constructed by translating English templates literally into Indonesian (or vice versa), the benchmark will understate authentic pragmatic divergence and introduce surface artifacts. Multi-realization native authoring and blinded native-speaker adjudication are mandatory.
- **Conflating language with culture:** Conditioning only on `id` vs. `en` ignores intra-language variation (register, regional dialects, institutional norms). Ablation F explicitly tests whether richer context conditioning ($c$) outperforms language-ID-only conditioning.
- **Over-interpreting linear probes as causal mechanisms:** Linearly decoding register or proposition identity from a latent vector demonstrates correlation, not causal function. Experiment D enforces fail-closed causal validation rules with norm-matched noise and orthogonal subspace controls.
- **Byte-level $\neq$ phonological validity:** UTF-8 bytes do not encode phonology. Especially for Indonesian (nearly phonemic Latin orthography) vs. English (deep opaque orthography), byte sharing cannot be interpreted as phonetic transfer.

---

## 4. Threats to External Validity

- **Two-language initial scope:** Focusing initially on Indonesian and English—both Latin-script languages—tests morphological, syntactic, and pragmatic divergence cleanly while holding UTF-8 script encoding relatively close. Findings on shared byte embeddings (`Level 0`) may not transfer directly to non-Latin scripts (e.g., Arabic, Devanagari, Hanzi, Javanese script) where multibyte UTF-8 sequences diverge sharply in byte length and entropy profiles.
- **Controlled scenarios vs. open-ended dialogue:** Multi-turn interactive pragmatics (turn-taking, repair, evolving social rapport) goes beyond single-turn controlled scenarios. Experiment B captures single-turn speech acts as a clean initial testbed, not the entirety of human pragmatics.
- **Small-scale vs. frontier-scale emergence:** Phenomena observed at diagnostic model scales (e.g., 50M–300M parameters) may shift at multi-billion-parameter scale (as in full BLT 1B–8B models).
