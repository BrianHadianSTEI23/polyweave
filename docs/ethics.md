# Ethical Considerations

PolyWeave investigates multilingual byte-level representation learning and cross-lingual pragmatic preservation between Indonesian and English. Although this repository currently contains only a research proposal, provisional synthetic templates, and CPU-only validation infrastructure, the broader research program carries concrete ethical considerations that must be addressed proactively.

---

## 1. Avoiding Cultural Essentialism and Language–Culture Conflation

- **Language identity $\neq$ culture:** A core methodological risk in cross-lingual pragmatics research is stereotyping all speakers of a language as sharing a single monolithic politeness norm (e.g., reducing Indonesian to uniform indirectness or English to uniform directness).
- **Mitigation:** LC-HBLT explicitly conditions pragmatic latents on situational context variables $c$ (register, social relationship, imposition, and institutional setting) alongside language $l$, and Experiment B collects **multiple acceptable realizations** per communicative scenario rather than a single canonical stereotype. Regional and sociolinguistic variation within Indonesian and English must be documented explicitly in annotation metadata.

## 2. Data Provenance, Privacy, and Non-Scraping Policy

- **No scraped private conversations:** Real-world interpersonal refusals, apologies, and workplace disagreements are sensitive. PolyWeave strictly prohibits scraping private chat logs, personal emails, or non-consensual conversational transcripts.
- **Controlled authoring and licensing:** Provisional seed records in `data/seed/` are synthetic, non-identifying templates released under `CC-BY-4.0`. Any future human-authored benchmark expansion must use consented contributors and verifiable open licenses.

## 3. Fair Annotator Labor and Transparency

- Independent native-speaker annotation and adjudication are essential for Experiment B and Experiment D. Future human annotation phases must ensure:
  - Informed consent regarding how annotations will be published and used,
  - Fair, locally appropriate compensation for native Indonesian and English annotators,
  - Transparent reporting of annotator demographics (at an aggregated, non-identifying level), instructions, and inter-annotator agreement.

## 4. Representation Integrity and Scientific Honesty

- **No fabricated claims:** This repository explicitly marks all current data as `synthetic_provisional` and all model-level experiments as **unexecuted**.
- **Risk of pragmatic manipulation:** Models with controllable pragmatic latents ($z_{\mathrm{pragmatic}, l, c}^{(2)}$) could theoretically be misused to craft deceptive or socially manipulative persuasive messages (e.g., phishing tailored to local honorific norms). Future checkpoint releases (if trained) should be accompanied by dual-use risk assessment and safety evaluation across languages and registers.

## 5. Compute and Environmental Footprint

- Basic repository development, schema validation, UTF-8 alignment, and unit tests are intentionally kept **CPU-only** with zero GPU requirement.
- Future model training phases (Experiment C) should prioritize compute-matched, modest-scale controlled ablations rather than redundant large-scale foundation model pretraining runs, and should log estimated FLOPs and energy usage alongside empirical results.
