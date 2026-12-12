# Limitations and Threats to Validity

This document explicitly records what PolyWeave has **not** yet established and enumerates the principal threats to internal, construct, external, and statistical validity in the proposed research program.

---

## 1. Current Project Status Limitations

1. **No empirical model validation yet:** No BLT, H-Net, HiLP, or LC-HBLT model has been trained, fine-tuned, or evaluated in this repository. All architectural equations (`docs/architecture.md`) and hypotheses (`H1`–`H4`) remain **untested proposals**.
2. **Provisional seed data only:** `data/seed/id_en_pragmatic_seed.jsonl` contains 24 author-drafted synthetic records (`native_review_status: synthetic_provisional`). Passing automated validation tests confirms software and schema integrity only—not linguistic validity or pragmatic divergence.
3. **Compute constraints:** Local hardware (CPU + NVIDIA RTX 3050 Laptop GPU with 4 GiB VRAM) cannot train full-scale BLT or LC-HBLT foundation models. Controlled model-level execution of Experiments A, C, and D requires external GPU compute or carefully scoped small-scale diagnostic models (which carry scale-generalization caveats).
4. **External baselines not reproduced:** Descriptions of BLT, H-Net, HiLP, and H-JEPA reflect their published papers/preprints. PolyWeave does **not** claim to have implemented their full training pipelines.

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
