# Related Work and Positioning Matrix

This document summarizes verified prior work across four research areas—byte-level sequence modeling, hierarchical predictive representations, multilingual representation interference, and cross-cultural pragmatics—and explicitly distinguishes **peer-reviewed publications** from **preprints** and **published claims** from **experiments reproduced in this repository**.

> **Reproduction Status Note:** None of the external architectures below (BLT, H-Net, HiLP, H-JEPA, ByT5, MEGABYTE) have been trained or reproduced inside this repository. All performance statements attributed to them reflect their respective original papers.

---

## 1. Byte-Level and Dynamically Chunked Language Models

### ByT5 (Xue et al., TACL 2022) — *Peer-reviewed*
- **Citation:** L. Xue et al., "ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models," *Transactions of the Association for Computational Linguistics*, vol. 10, pp. 291–306, 2022. DOI: `10.1162/tacl_a_00461`.
- **Established Contribution:** Demonstrated that operating directly on raw UTF-8 bytes eliminates tokenization brittleness and improves robustness to noise and morphological variation, especially in non-English languages, at the cost of significantly longer sequence lengths and quadratic attention overhead.

### MEGABYTE (Yu et al., NeurIPS 2023) — *Peer-reviewed*
- **Citation:** L. Yu, D. Simig, C. Flaherty, A. Aghajanyan, L. Zettlemoyer, and M. Lewis, "MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers," *NeurIPS 36*, 2023 (`arXiv:2305.07185`).
- **Established Contribution:** Reduced byte-sequence cost by grouping bytes into fixed-size patches processed by a Global Transformer and decoded by a Local Transformer. Fixed patch sizes, however, do not adapt compute to local information density.

### Byte Latent Transformer / BLT (Pagnoni et al., ACL 2025) — *Peer-reviewed (Outstanding Paper)*
- **Citation:** A. Pagnoni, R. Pasunuru, P. Rodríguez, J. Nguyen, B. Muller, M. Li, C. Zhou, L. Yu, J. E. Weston, L. Zettlemoyer, G. Ghosh, M. Lewis, A. Holtzman, and S. Iyer, "Byte Latent Transformer: Patches Scale Better Than Tokens," *Proceedings of ACL 2025*, pp. 9238–9258, 2025. DOI: `10.18653/v1/2025.acl-long.453` (`arXiv:2412.09871`).
- **Established Contribution:** Replaced fixed patches with **entropy-based dynamic patching** driven by a small byte-level entropy model, paired with a lightweight Local Encoder (using hash $n$-gram embeddings and cross-attention), a large Global Latent Transformer over patches, and a lightweight Local Decoder trained with autoregressive next-byte prediction. Matched tokenization-based scaling efficiency while improving character-level and long-tail robustness.
- **Unresolved Questions for PolyWeave:** BLT's byte $\rightarrow$ patch $\rightarrow$ global structure is a *computational* hierarchy, not a proven multi-level linguistic abstraction hierarchy. Furthermore, entropy patching is purely predictability-driven (raising **H1**: predictability–abstraction mismatch) and BLT shares its local encoder and global latent space uniformly across languages without modeling selective propositional vs. pragmatic separation (**H2**, **H3**).

### H-Net (Hwang, Wang, & Gu, ICLR 2026) — *Peer-reviewed*
- **Citation:** S. Hwang, B. Wang, and A. Gu, "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling," *ICLR 2026* (`arXiv:2507.07955`).
- **Established Contribution:** Eliminated external entropy estimators by introducing an end-to-end differentiable dynamic chunking mechanism embedded in a multi-stage hierarchical network (H-Net). Showed that one-stage and multi-stage byte-level H-Nets match or outperform BPE Transformers at matched compute and achieve large data-efficiency gains on languages/modalities with weak tokenization heuristics (e.g., Chinese, code, DNA).
- **Why H-Net Alone Does Not Resolve PolyWeave's Research Question:** Multi-stage end-to-end chunking solves *learned boundary segmentation*, not *selective multilingual representation factorization*. H-Net does not investigate whether shared byte primitives should feed language-conditioned local interpretation, nor does it separate shared cross-lingual propositional latents from language- and context-conditioned pragmatic latents or evaluate cross-lingual pragmatic negative transfer.

---

## 2. Hierarchical Predictive Representation Learning

### JEPA and I-JEPA (LeCun, 2022; Assran et al., CVPR 2023) — *Position Paper / Peer-reviewed*
- **Citations:** Y. LeCun, "A Path Towards Autonomous Machine Intelligence," OpenReview position paper (`BZ5a1r-kVsf`), 2022; M. Assran et al., "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture," *CVPR 2023*, DOI: `10.1109/CVPR52729.2023.01499`.
- **Established Contribution:** Formulated non-generative prediction in abstract latent space (with stop-gradient EMA target encoders) to avoid wasting capacity predicting unpredictable low-level surface details. Anti-collapse methods such as VICReg (Bardes, Ponce, & LeCun, ICLR 2022) provide explicit variance-covariance constraints against dimensional collapse.

### H-JEPA (Zhang et al., 2026) — *Preprint*
- **Citation:** W. Zhang, B. Terver, M. Rabbat, Y. LeCun, and R. Balestriero, "H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning," `arXiv:2610.06805`, 2026 (project: `https://h-jepa.com/`).
- **Established Contribution:** Extended JEPA to an end-to-end multi-level hierarchy of action-conditioned latent world models where higher levels predict over longer temporal horizons, discarding fast unpredictable visual variation to preserve slower task-relevant state for top-down planning.
- **Cautious Transfer to Language:** Visual world-model prediction and linguistic prediction are **not identical**. Visual dynamics evolve continuously in physical space, whereas language combines discrete morpho-syntax, non-local scope (e.g., negation), and context-dependent sociolinguistic pragmatics. PolyWeave transfers only the organizational principle of multi-horizon latent prediction while treating linguistic level specialization as a falsifiable hypothesis (**H4**).

### HiLP (Shi et al., 2026) — *Preprint*
- **Citation:** C. Shi, T. Pearce, M. Tomar, S. Sen, and J. Langford, "Hierarchical Latent Prediction for Language Models," `arXiv:2608.05806`, 2026.
- **Established Contribution:** Applied hierarchical latent prediction directly to language models by adding an auxiliary higher-level abstract latent predictor to mitigate multi-step rollout error accumulation in latent prediction, improving long-horizon belief-state coherence on coding and multi-step reasoning benchmarks and speculative decoding efficiency.
- **Why HiLP Alone Does Not Resolve PolyWeave's Research Question:** HiLP addresses *long-horizon latent rollout stability* over standard tokenized language models. It does not address byte-level multilingual substrate sharing, language-conditioned local encoding, pragmatic divergence across languages/registers, or selective factorization of shared propositional content vs. preserved pragmatic representations.

---

## 3. Multilingual Interference, Modularity, and Cross-Cultural Pragmatics

### Curse of Multilinguality & Negative Interference (Conneau et al., ACL 2020; Wang et al., EMNLP 2020; Pfeiffer et al., EMNLP 2020) — *Peer-reviewed*
- **Citations:** A. Conneau et al. (XLM-R, ACL 2020, DOI: `10.18653/v1/2020.acl-main.747`); Z. Wang, Z. C. Lipton, and Y. Tsvetkov (EMNLP 2020, DOI: `10.18653/v1/2020.emnlp-main.359`); J. Pfeiffer, I. Vulić, I. Gurevych, and S. Ruder (MAD-X, EMNLP 2020, DOI: `10.18653/v1/2020.emnlp-main.617`).
- **Established Contribution:** Documented capacity dilution ("curse of multilinguality") and parameter competition ("negative interference") in shared multilingual models affecting both high- and low-resource languages, and showed that modular language adapters (MAD-X) mitigate interference while preserving cross-lingual task transfer.

### Cross-Cultural Pragmatics and Politeness (Brown & Levinson, 1987; Blum-Kulka & Olshtain, 1984; Wierzbicka, 2003) — *Peer-reviewed*
- **Citations:** P. Brown and S. C. Levinson, *Politeness: Some Universals in Language Usage*, Cambridge University Press, 1987 (DOI: `10.1017/CBO9780511813085`); S. Blum-Kulka and E. Olshtain, "Requests and Apologies: A Cross-Cultural Study of Speech Act Realization Patterns (CCSARP)," *Applied Linguistics*, 5(3), 196–213, 1984 (DOI: `10.1093/applin/5.3.196`); A. Wierzbicka, *Cross-Cultural Pragmatics: The Semantics of Human Interaction* (2nd ed.), De Gruyter Mouton, 2003 (DOI: `10.1515/9783110220964`).
- **Established Contribution:** Demonstrated that requests, refusals, apologies, and disagreements vary systematically across languages and social structures along dimensions of Power ($P$), Social Distance ($D$), Imposition ($R$), directness scales, and external mitigation—and (via Wierzbicka) cautioned against assuming Anglo-centric universal mappings for pragmatic appropriateness. For Indonesian vs. English, address terms (*Bapak/Ibu*, *Kak*), external preparatory moves, and indirect refusal strategies encode essential relational meaning that literal translation erases.

### Causal Validation Methodology (Geiger et al., NeurIPS 2021; Zhang & Nanda, ICLR 2024) — *Peer-reviewed*
- **Citations:** A. Geiger, H. Lu, T. Icard, and C. Potts, "Causal Abstractions of Neural Networks," *NeurIPS 2021*; F. Zhang and N. Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods," *ICLR 2024*.
- **Established Contribution:** Established formal interchange intervention / activation patching frameworks demonstrating why correlational probe accuracy alone is insufficient to establish causal function and specifying matched controls and off-target effect checks.

---

## 4. Comparative Matrix: What Is Established vs. Unresolved

| System / Direction | Publication Status | Byte-Level Dynamic Segmentation | Multi-Scale Latent Prediction | Language-Conditioned Local Processing | Selective Proposition vs. Pragmatic Factorization | Causal Factorization Validation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ByT5** (Xue et al., 2022) | Peer-reviewed (TACL) | No (raw bytes) | No | No | No | No |
| **MEGABYTE** (Yu et al., 2023) | Peer-reviewed (NeurIPS) | Fixed patches | No | No | No | No |
| **BLT** (Pagnoni et al., 2025) | Peer-reviewed (ACL) | Yes (entropy) | No | No | No | No |
| **H-Net** (Hwang et al., 2026) | Peer-reviewed (ICLR) | Yes (learned multi-stage) | No | No | No | No |
| **H-JEPA** (Zhang et al., 2026) | Preprint (`arXiv:2610.06805`) | N/A (visual world model) | Yes (multi-horizon) | N/A | N/A | Planning ablations |
| **HiLP** (Shi et al., 2026) | Preprint (`arXiv:2608.05806`) | No (tokenized LMs) | Yes (auxiliary latent) | No | No | No |
| **MAD-X** (Pfeiffer et al., 2020) | Peer-reviewed (EMNLP) | No (subword) | No | Yes (adapters) | Task vs. language adapters (not pragmatic) | No |
| **PolyWeave / LC-HBLT** *(Proposed)* | **Research proposal (unexecuted)** | **Yes (lang-conditioned)** | **Yes (H-JEPA-inspired)** | **Yes (Level-0 adapters)** | **Yes ($z_{\mathrm{prop}}^{(2)}$ vs. $z_{\mathrm{prag},l,c}^{(2)}$)** | **Planned (Exp. D)** |

### Summary of Novelty Requirement

Merely adding multiple segmentation stages (already established by H-Net) or adding higher-level latent prediction to language models (already explored by HiLP) is **insufficient novelty**. PolyWeave's distinct scientific question lies in the **interaction** among five coupled mechanisms: (1) shared raw UTF-8 byte primitives, (2) language-conditioned local interpretation and patching, (3) selective cross-lingual sharing restricted to human-validated propositional content, (4) hierarchical multi-horizon latent prediction, and (5) explicit causal preservation of language- and context-conditioned pragmatic representations.
