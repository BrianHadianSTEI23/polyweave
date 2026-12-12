# Proposed Architecture: LC-HBLT (Language-Conditioned Hierarchical Byte Latent Transformer)

**Implementation Status:** Architectural specification and mathematical proposal only. **No LC-HBLT model has been implemented or trained in this repository.** See the [BLT Integration Roadmap](#blt-integration-roadmap) at the end of this document for how this specification maps onto future PyTorch / official BLT integration.

---

## 1. Design Philosophy and Core Distinctions

LC-HBLT extends the **Byte Latent Transformer (BLT)** (Pagnoni et al., ACL 2025) by incorporating (1) language-conditioned local byte interpretation, (2) factorized multi-level latent representations separating shared from language- and context-specific information, and (3) multi-scale predictive representation learning inspired by **H-JEPA** (Zhang et al., arXiv:2610.06805).

Four foundational guardrails govern the design:

1. **Computational hierarchy $\neq$ proven linguistic hierarchy:** BLT's byte $\rightarrow$ patch $\rightarrow$ global transformer computation creates a *computational* hierarchy, not a proven separation of morphological, syntactic, semantic, and pragmatic latent spaces. LC-HBLT treats emergent abstraction layers as empirical hypotheses to be tested, not assumed truths.
2. **Shared UTF-8 byte $\neq$ shared phoneme or meaning:** Identical byte values (e.g., ASCII `0x63` `'c'` in Indonesian *cara* `/tʃ/` vs. English *cat* `/k/`, or multibyte UTF-8 continuation bytes) share only an encoding substrate—never an assumed phonological, morphological, lexical, or semantic identity. A phonological representation layer may be investigated in a future extension only with validated phonological supervision.
3. **Language identity $\neq$ culture:** A single speaker modulates register, directness, and politeness within the same language depending on social relationship and institutional context. Conditioning must therefore extend beyond language ID $l$ to explicit conversational context variables $c$ (register, social relationship, imposition, and domain context).
4. **Visual world-model prediction $\neq$ linguistic prediction:** H-JEPA demonstrates multi-timescale prediction in continuous visual/embodied state spaces. Language evolves across discrete symbolic, syntactic, and pragmatic structures with non-local dependencies; LC-HBLT borrows the *organizational principle* of multi-horizon latent prediction without assuming structural isomorphism with visual world models.

---

## 2. Architectural Hierarchy

```text
Raw Multilingual UTF-8 Bytes (x_1, ..., x_T) + Context Metadata (l, c)
  │
  ▼
[Level 0] Shared 256-Byte Embedding Table + Hash N-Gram Context
  ├── Language-Conditioned Local Adapters & Local Encoder (per-language / conditioned)
  └── Language-Conditioned Dynamic Patching (entropy + language conditioning)
  │
  ▼
[Level 1] Intermediate Linguistic Composition Layer
  └── Factorized Latent: z_l^(1) = [ z_shared^(1) , z_specific,l^(1) ]
      (candidate scope: morphology, local syntax, phrase composition)
  │   + Level-1 Predictive Head P_1 (medium-horizon latent prediction)
  ▼
[Level 2] Global Communicative Abstraction Layer
  └── Factorized Latent: z_l^(2) = [ z_proposition^(2) , z_pragmatic,l,c^(2) ]
      (candidate scope: shared propositional content vs. language/context pragmatics)
  │   + Level-2 Predictive Head P_2 (long-horizon discourse/proposition prediction)
  │   + Selective Cross-Lingual Alignment L_content on z_proposition^(2) ONLY
  ▼
[Decoding] Language- & Context-Conditioned Local Decoder
  └── Cross-attends to patch/hierarchical states -> Autoregressive Next-Byte Prediction (L_byte_AR)
```

### Level 0 — Shared Bytes, Language-Conditioned Interpretation

- **Input:** Raw multilingual UTF-8 byte sequences $x = (x_1, \dots, x_T)$ with $x_t \in \{0, \dots, 255\}$, avoiding fixed subword tokenizers (BPE/Unigram) and tokenization asymmetry across scripts or morphologically rich languages.
- **Shared Component:** A single shared embedding table $E_{\mathrm{byte}} \in \mathbb{R}^{256 \times d_0}$ (augmented in BLT style with lightweight hash $n$-gram embeddings for local byte windows).
- **Language-Conditioned Components:**
  - Language identifier embeddings $e_l$ (initially $l \in \{\text{id}, \text{en}\}$, extensible to language-detection probabilities or soft routing weights for mixed-language/code-switched sequences as a future extension).
  - Lightweight **language-conditioned Local Encoder adapters** (inspired by MAD-X modular adapters, Pfeiffer et al., 2020) inserted into the Local Encoder transformer blocks so identical byte sequences can be interpreted according to language-specific orthographic and morpho-syntactic statistics.
  - **Language-conditioned dynamic patching:** Extends BLT's entropy-based patching by conditioning the patch-boundary entropy estimator on language $l$ (and optionally testing learned boundary gates), mitigating cross-lingual entropy threshold mismatch where one language systematically produces over-segmented or under-segmented patches.
- **Mixed-Language Future Extension:** Rather than a hard document-level language ID, future versions can condition each byte position $t$ on a continuous routing vector $w_t \in \Delta^{|L|-1}$ predicted by a lightweight byte-level language-identification head, enabling intra-sentential Indonesian–English code-switching.

### Level 1 — Linguistic Composition

- **Purpose:** Aggregate dynamically patched local byte sequences into intermediate representations that capture compositional linguistic regularities (candidate phenomena: morphological affixation, local syntactic constituency, phrase-level agreement, and language-specific grammatical conventions).
- **Factorized Representation:**
  $$z_l^{(1)} = \left[ z_{\mathrm{shared}}^{(1)},\; z_{\mathrm{specific}, l}^{(1)} \right] \in \mathbb{R}^{d_1^{\mathrm{sh}} + d_1^{\mathrm{sp}}}$$
  - $z_{\mathrm{shared}}^{(1)}$: Capacity shared across languages for transferable structural patterns (e.g., predicate-argument framing, clause boundaries, compositional recursion).
  - $z_{\mathrm{specific}, l}^{(1)}$: Dedicated language-conditioned subspace retaining language-specific morphology, word order, and grammatical markers without forcing cross-lingual collapse.
- **Non-Alignment Constraint:** No forced cross-lingual alignment loss is applied to $z_{\mathrm{specific}, l}^{(1)}$; the split is regularized to prevent redundancy and collapse while allowing empirical specialization.

### Level 2 — Communicative Abstraction

- **Purpose:** Operate at global patch/discourse resolution to model longer-range communicative content separately from sociolinguistic and pragmatic realization.
- **Factorized Representation:**
  $$z_l^{(2)} = \left[ z_{\mathrm{proposition}}^{(2)},\; z_{\mathrm{pragmatic}, l, c}^{(2)} \right] \in \mathbb{R}^{d_2^{\mathrm{prop}} + d_2^{\mathrm{prag}}}$$
  where:
  - $l$ denotes the language (`id`, `en`, or future languages),
  - $c$ denotes relevant conversational context (register, social relationship, imposition level, and institutional/personal/professional setting),
  - $z_{\mathrm{proposition}}^{(2)}$ represents shared propositional or event-level communicative content, and
  - $z_{\mathrm{pragmatic}, l, c}^{(2)}$ represents context- and language-conditioned pragmatic and sociolinguistic information (politeness framing, directness, honorifics, mitigation, and relational stance).
- **Context Conditioning:** Context embedding $e_c = f_{\mathrm{ctx}}(\text{register}, \text{relationship}, \text{domain})$ is injected via FiLM/cross-attention or conditioning tokens into the pragmatic pathway, enabling a single language to span casual peer utterances and formal superior-directed utterances without conflating register with language identity.

### Decoding — Local Decoder

- Following BLT, the Local Decoder maps global and intermediate representations back to byte-level predictions via reverse cross-attention over patch states and causal local self-attention over preceding bytes.
- In LC-HBLT, the Local Decoder receives both $z_{\mathrm{proposition}}^{(2)}$ and $z_{\mathrm{pragmatic}, l, c}^{(2)}$ (alongside Level-1 skip pathways and language conditioning) so autoregressive byte generation remains grounded in both shared content and context-appropriate pragmatic form.

---

## 3. Mathematical Objectives (Proposed Formulation)

> **Epistemic Caveat:** All loss terms below are **proposed mathematical formulations**, not validated training recipes. Hyperparameters ($\lambda_k, \alpha, \beta, \gamma$) and architectural bottleneck dimensions require empirical sweeps before making performance claims.

### 3.1 Autoregressive Next-Byte Loss ($L_{\mathrm{byte\_AR}}$)

Standard teacher-forced cross-entropy over the 256-value UTF-8 byte sequence:
$$L_{\mathrm{byte\_AR}} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}, l, c)$$
This anchors the model to lossless surface realization and provides direct comparability with BLT via bits-per-byte (`bpb`).

### 3.2 Hierarchical Latent Predictive Objective ($L_{\mathrm{hierarchical}}$)

Inspired by H-JEPA (Zhang et al., 2026) and HiLP (Shi et al., 2026), each hierarchical level $k \in \{1, 2\}$ includes a predictor network $P_k$ that predicts future target latent representations from preceding context latents across increasing prediction horizons $h_k$ ($h_2 > h_1$):
$$L_{\mathrm{hierarchical}} = \sum_{k=1}^{K} \lambda_k \, d\!\left( P_k\!\left(z_{\mathrm{context}}^{(k)},\, \Delta_k\right),\; \operatorname{sg}\!\left(\tilde{z}_{\mathrm{target}}^{(k)}\right) \right)$$

Variable definitions:
- $k \in \{1, \dots, K\}$ (initially $K = 2$): Hierarchical representation level index.
- $\lambda_k > 0$: Level-specific loss weight balancing prediction across timescales.
- $z_{\mathrm{context}}^{(k)}$: Context latent state produced by the online encoder at level $k$ over preceding patches/spans.
- $\Delta_k$: Relative horizon or span offset conditioning variable (increasing span horizon across levels, e.g., multi-patch phrase horizon at $k=1$ and multi-clause/utterance horizon at $k=2$).
- $P_k(\cdot)$: Lightweight level-$k$ latent predictor network (e.g., narrow Transformer or MLP predictor).
- $\tilde{z}_{\mathrm{target}}^{(k)}$: Target latent state for the future span produced by an exponential moving average (EMA) target encoder $\bar{\theta}$ to stabilize training.
- $\operatorname{sg}(\cdot)$: Stop-gradient operator preventing trivial gradient flow directly into the target encoder.
- $d(\cdot, \cdot)$: Distance metric in latent space (e.g., smooth $L_1$ or cosine distance on $\ell_2$-normalized projections).

**Important qualification:** Increasing prediction scopes across levels $k=1 \to k=2$ is expected to encourage slower-varying representations at higher levels, but we explicitly **do not** assume that $k=1$ and $k=2$ correspond 1-to-1 with manually defined linguistic labels ("syntax" vs. "pragmatics"). What each level actually encodes must be measured empirically via probes and causal interventions.

### 3.3 Selective Cross-Lingual Propositional Alignment ($L_{\mathrm{content}}$)

Only on **independently human-adjudicated parallel pairs** verified as propositionally equivalent (`equivalence_status == "verified_propositional_equivalent"` and `native_review_status == "independently_adjudicated"`), apply an alignment objective **strictly to the propositional subspace**:
$$L_{\mathrm{content}} = d_{\mathrm{align}}\!\left( z_{\mathrm{proposition}, \mathrm{EN}}^{(2)},\; z_{\mathrm{proposition}, \mathrm{ID}}^{(2)} \right)$$
where $d_{\mathrm{align}}$ may be implemented as symmetric InfoNCE / cosine alignment with in-batch negatives (drawn from distinct `proposition_id` scenarios) to prevent trivial collapse of $z_{\mathrm{proposition}}^{(2)}$ to a constant vector.

**Crucial restriction:** $L_{\mathrm{content}}$ is **never** applied to $z_{\mathrm{specific}, l}^{(1)}$, $z_{\mathrm{pragmatic}, l, c}^{(2)}$, or the full unfactorized state $z_l^{(2)}$. Machine-generated translations or unverified provisional seed pairs are **excluded** from supervised alignment.

### 3.4 Pragmatic Conditioning Objective ($L_{\mathrm{pragmatic}}$)

On labeled pragmatic evaluation/training splits (separate from held-out test scenarios), an auxiliary multi-head objective encourages $z_{\mathrm{pragmatic}, l, c}^{(2)}$ to encode observable pragmatic dimensions (register, directness, speech-act realization style, and social-relationship compatibility) without leaking pragmatic labels into $z_{\mathrm{proposition}}^{(2)}$:
$$L_{\mathrm{pragmatic}} = \sum_{m \in \mathcal{M}_{\mathrm{prag}}} w_m \, \mathcal{L}_{\mathrm{CE}}\!\left( g_m\!\left(z_{\mathrm{pragmatic}, l, c}^{(2)}\right),\, y_m \right)$$
where $\mathcal{M}_{\mathrm{prag}} = \{\text{register}, \text{directness}, \text{speech\_act}, \text{relationship}\}$. During pure unsupervised pretraining (when pragmatic annotations are absent), $\beta = 0$ and pragmatic structure is tested as an emergent property of language+context conditioning and $L_{\mathrm{byte\_AR}}$.

### 3.5 Anti-Collapse and Factorization Regularization ($L_{\mathrm{regularization}}$)

Joint-embedding predictive architectures can suffer from representation collapse (all latents mapping to a constant) or subspace leakage (all information collapsing into one branch of a factorized vector). $L_{\mathrm{regularization}}$ combines:

1. **Variance–Covariance Regularization (VICReg-style; Bardes et al., ICLR 2022):** Enforces per-dimension standard deviation above a floor $\tau$ and penalizes off-diagonal covariance across latent dimensions within a batch, preventing dimensional collapse.
2. **Cross-Subspace Decorrelation (Orthogonality / Covariance Penalty):** Penalizes linear cross-covariance between $z_{\mathrm{proposition}}^{(2)}$ and $z_{\mathrm{pragmatic}, l, c}^{(2)}$ (and between $z_{\mathrm{shared}}^{(1)}$ and $z_{\mathrm{specific}, l}^{(1)}$) to discourage trivial duplication across subspaces, while acknowledging that orthogonality is a soft regularizer rather than proof of causal disentanglement.
3. **Target Encoder Stabilization:** EMA weight updates $\bar{\theta} \leftarrow \mu \bar{\theta} + (1 - \mu) \theta$ with cosine schedule $\mu \to 1$ combined with stop-gradient $\operatorname{sg}(\cdot)$.
4. **Reconstruction Anchor:** Because $L_{\mathrm{byte\_AR}}$ reconstructs raw UTF-8 bytes from the combined latent states, LC-HBLT retains a natural reconstruction anchor against full collapse; however, $L_{\mathrm{byte\_AR}}$ alone does *not* prevent the hierarchical predictor heads from ignoring higher-level latents, making EMA + variance-covariance regularization essential.

### 3.6 Total Proposed Objective

$$L_{\mathrm{total}} = L_{\mathrm{byte\_AR}} + L_{\mathrm{hierarchical}} + \alpha\, L_{\mathrm{content}} + \beta\, L_{\mathrm{pragmatic}} + \gamma\, L_{\mathrm{regularization}}$$

- Stage 1 (Unsupervised multilingual byte pretraining): $\alpha = 0, \beta = 0$, optimizing $L_{\mathrm{byte\_AR}} + L_{\mathrm{hierarchical}} + \gamma L_{\mathrm{regularization}}$.
- Stage 2 (Selective cross-lingual & pragmatic adaptation on human-adjudicated data): $\alpha > 0, \beta \ge 0$, strictly respecting scenario-grouped train/val/test splits.

---

## 4. BLT Integration Roadmap

Because this repository currently establishes the research specification and CPU-only dataset infrastructure (without training foundation models or fabricating a fake BLT reproduction), full LC-HBLT implementation is staged as follows:

| Phase | Module Target | Dependency on Official BLT (`facebookresearch/blt`) | Compute Requirement |
| :--- | :--- | :--- | :--- |
| **Phase 0 (Current)** | Data schema, UTF-8 alignment, zero-leakage splitting, validation suite, annotation protocols | None (CPU standard library) | Local CPU |
| **Phase 1** | Official BLT checkpoint/code integration + Experiment A diagnostic harnesses (bpb, patch density, structural stress suites) | Reuse `bytelatent` Local Encoder, entropy patcher, Global Transformer, Local Decoder | Multi-GPU / cloud compute (beyond 4 GiB RTX 3050 for full 1B–8B models; small ~50M–150M diagnostic models feasible on single mid/high-VRAM GPU) |
| **Phase 2** | Level-0 language-conditioned local adapters + language-conditioned entropy patcher | Fork `LocalEncoder` & `Patcher` modules to inject language embeddings and residual bottleneck adapters | Multi-GPU training |
| **Phase 3** | Level-1 / Level-2 factorized projections + EMA target encoder + $P_1, P_2$ hierarchical predictors + VICReg regularization | Wrap `GlobalTransformer` layers with split latent projections and stop-gradient EMA branch | Multi-GPU training |
| **Phase 4** | Selective alignment ($L_{\mathrm{content}}$) on human-adjudicated Indonesian–English dataset + Experiment D activation patching harness | Hook interfaces on $z_{\mathrm{proposition}}^{(2)}$ and $z_{\mathrm{pragmatic}, l, c}^{(2)}$ with matched controls | Single/Multi-GPU evaluation |
