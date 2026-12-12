# PolyWeave — Experiment E2 Research Report: Minimal Trainable LC-HBLT Proof-of-Concept

**Experiment ID:** `E2 — Trainable LC-HBLT Proof-of-Concept & Bounded Hypothesis Evaluation`  
**Date:** `2026-12-13`  
**Starting Commit:** `2c032ef`  
**Execution Device:** Local workstation CPU (`12th Gen Intel(R) Core(TM) i5-12500H`, `torch==2.14.1+cu126`, deterministic single-thread `seed=42`)  
**Dataset:** `data/annotation/researcher_annotated_pilot.jsonl` (`24` utterances: `12 id`, `12 en`; `12` pairs across `6` scenarios; `9` exact pairs across `5` canonical propositions; `3` partial pairs retained for pragmatic evaluation only; `native_review_status = "human_reviewed_single"`; `0` independently adjudicated pairs)  
**Machine-Readable Results:** [`experiment_results.json`](experiment_results.json) · [`environment.md`](environment.md)

> **Epistemic Status & Capacity Caveat:** Experiment E2 evaluates a **tiny (`38,128`-parameter) from-scratch CPU prototype** of LC-HBLT trained on only `20` utterances per LOSO fold (`7–8` exact pairs). It is **not** equivalent in capacity to official `facebook/blt-1b`, uses a **training-fold bigram byte-surprisal proxy** for patching rather than `facebook/blt-entropy`, and relies on single-researcher pilot labels (`human_reviewed_single`). **No statistical significance, full LC-HBLT validation, or general multilingual claims are made.**

---

## 1. Architecture Implemented (`src/polyweave/lc_hblt.py`)

All E2 models accept strictly raw UTF-8 byte indices $b_t \in \{0, \dots, 255\}$ and language ID $l \in \{\text{id}, \text{en}\}$ (no target labels, `pair_id`, `proposition_id`, or `scenario_id` ever enter the forward pass):

- **Level 0 (Shared Byte Substrate + Language-Conditioned Local Interpretation):** Shared byte embedding table $E_b \in \mathbb{R}^{256 \times 32}$, 2-layer strictly causal dilated temporal encoder (`CausalTemporalEncoder`, kernel size `3`, dilations `1, 2`), language embedding $e_l \in \mathbb{R}^{16}$, residual FiLM adapter $h'_t = (1 + \gamma_l) \odot h_t + \beta_l$, autoregressive next-byte head `Linear(32 -> 256)`, and UTF-8-safe patch pooling from `ByteSurprisalPatcher` (fitted strictly on training-fold bytes).
- **Level 1 (Factorized Linguistic Composition):** Causal patch temporal encoder outputting $z_l^{(1)} = [z_{\mathrm{shared}}^{(1)} \in \mathbb{R}^{16},\; z_{\mathrm{specific},l}^{(1)} \in \mathbb{R}^{16}]$ (with language FiLM on $z_{\mathrm{specific},l}^{(1)}$) and a causal stop-gradient next-patch predictor $P_1(z_m^{(1)}) \to \mathrm{sg}(z_{m+1}^{(1)})$.
- **Level 2 (Communicative Abstraction):** $z_l^{(2)} = [z_{\mathrm{proposition}}^{(2)} \in \mathbb{R}^{16},\; z_{\mathrm{pragmatic},l,c}^{(2)} \in \mathbb{R}^{16}]$, where $z_{\mathrm{proposition}}^{(2)}$ reads only from $z_{\mathrm{shared}}^{(1)}$ and $z_{\mathrm{pragmatic},l,c}^{(2)}$ reads from $[z_{\mathrm{specific},l}^{(1)}, c_{\mathrm{internal}}]$ (purely internal sequence summary, zero label input) with language FiLM, paired with a longer-horizon causal predictor $P_2$ (first-half prefix $\to \mathrm{sg}(\text{second-half } z^{(2)})$) and per-language pragmatic heads on $z_{\mathrm{pragmatic},l,c}^{(2)}$.
- **Composite Objective (Fixed Pre-Registered Coefficients, Zero Sweeps):**
  $$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{byte\_AR}} + \lambda_h \mathcal{L}_{\mathrm{hierarchical}} + \alpha \mathcal{L}_{\mathrm{content}} + \beta \mathcal{L}_{\mathrm{pragmatic}} + \gamma \mathcal{L}_{\mathrm{regularization}}$$
  with $\lambda_h = 0.5$ (`0.0` in `LC-HBLT-NoHier`), $\alpha = 1.0$ (symmetric multi-positive InfoNCE grouped by canonical `proposition_id`, $T = 0.2$), $\beta = 1.0$, $\gamma = 0.2$ (cross-covariance separation + variance floor), `AdamW(lr=3e-3, weight_decay=1e-2)`, `40` epochs, `grad_clip=1.0`, `seed=42`.
- **Controlled Variants Compared:**
  - `ByteFlat` (`48,104` params): Shared 256-byte embedding + 2-layer causal encoder (`d=64`) + single shared `32`-d latent + pooled pragmatic heads; no language FiLM, patching, or hierarchy.
  - `LC-HBLT-SharedPatch` (`38,128` params): Identical to `LC-HBLT` except shared (non-language-conditioned) bigram surprisal patcher.
  - `LC-HBLT-NoHier` (`38,128` params): Identical to `LC-HBLT` except $\lambda_h = 0.0$.
  - `LC-HBLT` (`38,128` params): Full proposed prototype.

---

## 2. E1 (Frozen BLT-1B) vs. E2 (Trainable LC-HBLT Prototype) Summary

All retrieval metrics use **proposition-level multi-positive relevance** over the fixed `9`-candidate exact-pair English bank inside a single fold-specific representation space. Pragmatic metrics use **training-only class-support filtering** (`min support = 2`).

| Model | Params / Mode | Held-Out `bpb` | Prop. R@1 (`n=9`) | Prop. R@5 | Prop. MRR | Shuf. Ctrl R@1 / MRR | `directness` Acc (F1) [Ctrl] | `register_verified` Acc (F1) [Ctrl] | `social_rel` Acc (F1) [Ctrl] (Cov) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1 C0** *(Frozen BLT-1B)* | `2048→32` linear | `1.474`* | `0.4444` | `0.8889` | `0.6148` | `0.0000 / 0.3519` | `0.6667` [0.4167] | `0.4167` [0.2083] | `0.4583` [0.5000] (`1.00`) |
| **E1 C1** *(Frozen BLT-1B)* | `2048→32` linear | `1.474`* | `0.4444` | `0.8889` | `0.6148` | `0.0000 / 0.3889` | `0.7500` [0.3750] | `0.5833` [0.3750] | `0.7500` [0.5000] (`0.833`) |
| **E1 C2** *(Frozen BLT-1B)* | `2048→16+16` lin. | `1.474`* | **`0.6667`** | `0.8889` | **`0.7444`** | `0.2222 / 0.5185` | `0.7083` [0.3750] | **`0.6667`** [0.3333] | **`0.9000`** [0.3000] (`0.833`) |
| **ByteFlat** *(E2 From-Scratch)* | `48,104` CPU | **`3.988`** | `0.0000` | `0.5556` | `0.2782` | `0.3333 / 0.5066` | `0.5833` (`0.580`) [0.417] | `0.5000` (`0.383`) [0.250] | `0.6667` (`0.475`) [0.333] (`1.00`) |
| **LC-HBLT-SharedPatch** *(E2)* | `38,128` CPU | `4.225` | `0.1111` | `0.7778` | `0.3981` | `0.4444 / 0.6481` | `0.6250` (`0.624`) [0.250] | `0.2917` (`0.180`) [0.375] | `0.6500` (`0.642`) [0.450] (`0.833`) |
| **LC-HBLT-NoHier** *(E2)* | `38,128` CPU | `4.308` | `0.3333` | `1.0000` | `0.5778` | `0.2222 / 0.4279` | `0.6250` (`0.624`) [0.375] | `0.3333` (`0.302`) [0.417] | `0.7000` (`0.686`) [0.350] (`0.833`) |
| **LC-HBLT** *(E2 Full)* | `38,128` CPU | `4.237` | `0.4444` | `1.0000` | `0.6574` | `0.3333 / 0.5714` | `0.5833` (`0.580`) [0.333] | `0.3750` (`0.231`) [0.458] | `0.6500` (`0.642`) [0.400] (`0.833`) |

*\*E1 frozen BLT-1B pretrained zero-shot `bpb` average across the 24 utterances (`1.789` ID, `1.160` EN) is shown strictly for scale reference, not as a capacity-matched competitor to from-scratch `38K–48K` models.*

---

## 3. Detailed Hypothesis-by-Hypothesis Evaluation

### H1 — Predictability–Abstraction Mismatch (Patching Proxy Analysis)
- **Official BLT-1B Telemetry (E1 Stage A):** Shared `facebook/blt-entropy` segmented Indonesian into `73.75` patches/utterance (`1.562` bytes/patch) vs. English `28.42` patches (`3.777` bytes/patch) — a `2.60×` patch-count ratio.
- **E2 Training-Fold Bigram Surprisal Proxy (UTF-8-Safe, Explicitly NOT `facebook/blt-entropy`):**

| Variant | Lang | Mean Patches | Bytes / Patch | Mean Patch Len (Observed Max) | Held-Out `bpb` | Prop. Retrieval R@1 / MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LC-HBLT-SharedPatch` | `id` / `en` | `41.92` / `49.00` | `2.694` / `2.071` | `2.718` (`8`) / `2.077` (`10`) | `4.113` / `4.337` (`4.225` avg) | `0.1111` / `0.3981` |
| `LC-HBLT` (Lang-Cond. Patch) | `id` / `en` | `48.33` / `48.58` | `2.336` / `2.089` | `2.385` (`8`) / `2.118` (`10`) | `4.112` / `4.362` (`4.237` avg) | `0.4444` / `0.6574` |

- **UTF-8 Patch-Size Semantics (`max_patch_bytes = 8`):** In `ByteSurprisalPatcher.patch_spans()`, `max_patch_bytes = 8` is a **nominal boundary target** checked only at UTF-8 codepoint start indices (`(idx - patch_start) >= 8`), **not a strict hard 8-byte cap**. Whenever a patch already contains `7` ASCII bytes (`7 < 8`) and the next character is a 3-byte UTF-8 punctuation symbol (such as `“` `U+201C` in `REC-004` or `—` `U+2014` in `REC-014`), the patch retains the full multibyte codepoint to preserve UTF-8 integrity and splits at the next codepoint start (`10` bytes). Across the 6 LOSO folds, observed maximum patch lengths are **`8` bytes for Indonesian** and **`10` bytes for English** (`max_patch_len` in `experiment_results.json`).
- **Interpretation & Quantile-Normalization Caveat:** Under the E2 bigram proxy, language-conditioned surprisal calibration changes patch-density allocation across languages (reducing the Indonesian–English bytes/patch difference from `0.623` to `0.247`) while maintaining approximately similar held-out byte-prediction performance (`4.237` vs. `4.225` bpb overall; `4.112` vs. `4.113` bpb in Indonesian) and higher retrieval MRR (`0.657` vs. `0.398`). However, because the language-conditioned patcher fits separate per-language bigram models with separate per-language 65th-percentile thresholds, it deliberately normalizes the boundary-decision distributions across languages; reduced cross-lingual patch-density difference therefore cannot independently demonstrate better alignment with morphology, syntax, or linguistically important structures.
- **Conclusion:** **Language-conditioned patch calibration demonstrates a preliminary mechanism-level effect; the core predictability–abstraction mismatch hypothesis remains unvalidated pending structural and linguistic boundary evaluation.**

### H2 — Pragmatic Divergence
- **E2 Pragmatic Metrics & Coverage:** `directness` (`24/24`, cov `1.00`) and `register_verified` (`24/24`, cov `1.00`) have full coverage across all models; `social_relationship_verified` has `20/24` coverage (`0.8333`, `4` `"unfamiliar"` validation records excluded in `SCN-003` and `SCN-005`) for per-language LC-HBLT heads vs. `24/24` (`1.00`) for pooled `ByteFlat`.
- **Negative Finding in E2 From-Scratch:** While E1 showed pragmatic flattening in pooled `C0` (`register = 0.4167`, `social_rel = 0.4583`) relative to factorized `E1 C2` (`0.6667`, `0.9000`), in E2 from-scratch `ByteFlat` **outperformed** all three `LC-HBLT` variants on `register_verified` (`0.5000`, Macro-F1 `0.3833`, ctrl `0.2500` vs. `LC-HBLT` `0.3750`, F1 `0.2308`, ctrl `0.4583`). All three from-scratch `LC-HBLT` variants fell below their shuffled-label controls on 3-class `register_verified`, indicating that `10` utterances per language per fold (`~3` per register class) cannot train from-scratch per-language pragmatic heads reliably.
- **Conclusion:** *Mixed / not supported in E2 from-scratch (exploratory signal in frozen E1 only).*

### H3 — Selective Representation Sharing
- **E2 Retrieval & Separation:** `LC-HBLT` (`38,128` params) substantially outperformed `ByteFlat` (`48,104` params) on proposition-level retrieval (`R@1 = 0.4444` vs. `0.0000`; `MRR = 0.6574` vs. `0.2782`; `mean pos/neg cosine = +0.4600/+0.0780` vs. `+0.0514/+0.1221`, where `ByteFlat` fell below its own shuffled control `MRR = 0.5066`), while keeping cross-subspace correlation moderate (`mean |r| = 0.2143`, Frobenius `4.1867`).
- **Explicit Trade-off:** `LC-HBLT`'s proposition retrieval gain over `ByteFlat` comes alongside weaker `register_verified` (`0.3750` vs. `0.5000`) and higher held-out `bpb` (`4.237` vs. `3.988`). Furthermore, causal interchange validation (Experiment D) has not yet been run.
- **Conclusion:** *Partially supported preliminarily for cross-lingual retrieval; overall inconclusive due to pragmatic/bpb trade-off and absent causal validation.*

### H4 — Hierarchical Predictive Advantage (Fold-Level Held-Out Comparison)

| Held-Out Fold | `ByteFlat` `bpb` (`48.1K`) | `LC-HBLT-NoHier` `bpb` / Next-Patch (`38.1K`, $\lambda_h=0$) | `LC-HBLT` `bpb` / Next-Patch (`38.1K`, $\lambda_h=0.5$) |
| :--- | :---: | :---: | :---: |
| `SCN-001` | `4.169` | `4.345` / `2.0585` | `4.192` / `0.6200` |
| `SCN-002` | `3.835` | `4.136` / `1.9194` | `4.116` / `0.4451` |
| `SCN-003` | `3.936` | `4.279` / `2.0549` | `4.220` / `0.4328` |
| `SCN-004` | `4.225` | `4.422` / `2.0204` | `4.343` / `0.4300` |
| `SCN-005` | `3.986` | `4.493` / `1.8543` | `4.511` / `0.3219` |
| `SCN-006` | `3.779` | `4.173` / `2.1918` | `4.039` / `0.6695` |
| **OOF Mean** | **`3.988`** (`36.0s`) | `4.308` / `2.0165` (`65.3s`) | `4.237` / `0.4866` (`66.9s`) |

- **Interpretation:** Within the parameter-matched `38,128`-param LC-HBLT architecture, enabling $\mathcal{L}_{\mathrm{hierarchical}}$ ($\lambda_h = 0.5$) improves held-out `bpb` in **5/6 folds** (`4.308 → 4.237`, `-0.071` bpb) and improves proposition retrieval (`R@1`: `0.3333 → 0.4444`; `MRR`: `0.5778 → 0.6574`). (Note: lower `val_next_patch_loss` `0.4866` vs. `2.0165` is an operational sanity check only, since predictor $P_1$ is untrained when $\lambda_h = 0$.) Crucially, however, **neither LC-HBLT variant beats `ByteFlat` on held-out `bpb` (`3.988`)** or training speed (`36.0s` vs. `66.9s`), because `ByteFlat` dedicates `d=64` exclusively to byte continuation without hierarchical bottlenecking.
- **Conclusion:** *Not supported overall (weak preliminary ablation gain over `LC-HBLT-NoHier`, outperformed by `ByteFlat` on held-out `bpb`; long-range structural benchmarks remain unexecuted).*

---

## 4. Hypothesis Assessment Matrix

| Hypothesis | Test Executed | Key Measured Evidence | Weakest Justified Conclusion |
| :--- | :--- | :--- | :--- |
| **H1** | Official BLT-1B patching telemetry (E1) + training-fold bigram surprisal proxy (E2) | BLT-1B: `73.75` ID vs `28.42` EN patches (`1.56` vs `3.78` B/patch). E2 proxy: lang-cond. calibration shifts B/patch difference `0.623→0.247` (observed max `8` B ID / `10` B EN) at ~unchanged `bpb` (`4.237` vs `4.225`) and MRR `0.657` vs `0.398`; per-language quantile thresholds normalize distributions by construction. | **Language-conditioned patch calibration demonstrates a preliminary mechanism-level effect; the core predictability–abstraction mismatch hypothesis remains unvalidated pending structural and linguistic boundary evaluation.** |
| **H2** | Out-of-fold LOSO pragmatic preservation across E1 & E2 (`directness`, `register_verified`, `social_relationship_verified`) | E1 pooled `C0` drops on `register` (`0.417`) & `social_rel` (`0.458`), but in E2 from-scratch `ByteFlat` (`0.500`) beats `LC-HBLT` (`0.375`, below `0.458` ctrl) on `register_verified`. | **Not supported in E2 from-scratch (mixed / exploratory in E1)** |
| **H3** | Proposition-level multi-positive retrieval + pragmatic retention + separation (E1 & E2) | E2 `LC-HBLT` beats `ByteFlat` on retrieval (`MRR 0.657` vs `0.278`, `R@1 0.444` vs `0.000`, `mean |r| = 0.214`), but loses on `register` (`0.375` vs `0.500`) and `bpb` (`4.237` vs `3.988`); Experiment D causal tests unexecuted. | **Partially supported preliminarily (retrieval only; overall inconclusive)** |
| **H4** | Held-out `bpb`, next-patch loss, and retrieval for `LC-HBLT` ($\lambda_h=0.5$) vs `LC-HBLT-NoHier` ($\lambda_h=0$) vs `ByteFlat` | Beats `LC-HBLT-NoHier` on `bpb` in 5/6 folds (`4.237` vs `4.308`) and retrieval (`MRR 0.657` vs `0.578`), but loses to `ByteFlat` on `bpb` (`3.988`, `36.0s` vs `66.9s`). | **Not supported overall (weak ablation gain only)** |
