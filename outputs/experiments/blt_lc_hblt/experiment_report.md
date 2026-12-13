# Experiment E3 Report: Pretrained-BLT-Backed LC-HBLT Sidecar

**Project:** PolyWeave (`BrianHadianSTEI23/polyweave`)  
**Experiment ID:** `E3_PRETRAINED_BLT_LC_HBLT_SIDECAR`  
**Status:** `COMPLETED_E3_OFFICIAL_BLT1B_SIDECAR`  
**Official Pretrained Backbone (Frozen):** [`facebook/blt-1b`](https://huggingface.co/facebook/blt-1b) + [`facebook/blt-entropy`](https://huggingface.co/facebook/blt-entropy) via [`facebookresearch/blt`](https://github.com/facebookresearch/blt) (`model_substituted = false`)  
**Attachment Point:** Read-only forward hook on `blt_model.global_transformer` (`dim = 2048`)  
**Dataset:** `data/annotation/researcher_annotated_pilot.jsonl` (`n = 24` utterances: `12` Indonesian, `12` English; `6` scenarios; `9` exact alignment pairs across `5` propositions; `3` partial pairs retained for pragmatic evaluation; `native_review_status = "human_reviewed_single"`; `0` independently adjudicated pairs)  
**Validation Protocol:** 6-fold Leave-One-Scenario-Out (LOSO) with zero scenario, pair, or proposition leakage; proposition-level multi-positive alignment and retrieval; training-only pragmatic class-support filtering (`min_support = 2`).

> **Epistemic Boundary & Scope Notice:** All results below are exploratory pilot measurements on `n = 24` single-researcher-annotated utterances (`9` exact pairs across `5` propositions). Because this pilot dataset does not provide external conversational history or independent speaker metadata, E3 evaluates **language-conditioned pragmatic representation** rather than full context-conditioned pragmatics. No statistical significance is claimed. E1 (frozen BLT-1B linear probes), E2 (from-scratch 38.1K-parameter CPU LC-HBLT proof-of-concept), and E3 (pretrained BLT-1B + trainable sidecar) are reported separately and must not be conflated.

---

## 1. Execution & Hardware Provenance

| Stage | Environment | Details |
|---|---|---|
| Stage 1 (Live BLT-1B Extraction & Invariance Check) | Google Colab Pro (`NVIDIA A100-SXM4-40GB`, `39.49 GiB` VRAM) | Official `facebook/blt-1b` + `facebook/blt-entropy` in `bf16` (`attn_impl="sdpa"` for self-attention, native `torch.compile(flex_attention, dynamic=True)` for cross-attention); load `37.79 s`, inference `21.28 s`, peak VRAM `9,077.04 MiB` allocated / `9,162.0 MiB` reserved. |
| Stage 2 (6-Fold LOSO Sidecar Training & Evaluation) | Colab VM CPU (`Python 3.13.16`, deterministic `seed = 42`, `epochs = 50`) | `A_BLT_Frozen` (`9.23 s`), `B_BLT_LC` (`54.10 s`), `C_BLT_LC_H` (`59.08 s`), `D_BLT_LC_H_SharedOnly` (`49.18 s`). |
| Local Verification | Local Linux (`Python 3.13.18`, `torch 2.14.1`, `pytest 9.2.0`) | Verified artifact bundle SHA-256 (`c6828f3c3375...`) imported cleanly via `scripts/import_colab_outputs.py`; all `65` repository tests pass (including `12` E3-specific unit & regression tests). |

*Note:* Executing on Colab A100 does **not** establish local NVIDIA RTX 3050 (4 GB VRAM) compatibility.

---

## 2. Core Architectural Requirement: Byte-Generation Invariance (`ΔBPB == 0`)

The central architectural requirement for E3 is that adding LC-HBLT must never degrade BLT's native byte-level language-modeling capability:

$$\text{Core BPB}_{\text{LC-HBLT}} \le \text{Core BPB}_{\text{BLT}}.$$

Because `PretrainedBLTWithLCHBLTSidecar` freezes `facebook/blt-1b` and `facebook/blt-entropy` and reads detached `global_transformer` patch states via a read-only hook, the native BLT byte-generation pathway is strictly unmodified ($\Delta\text{BPB} = 0$ by construction; distillation coefficient $\lambda_{\text{KD}} = 0.0$ rather than a vacuous zero-KL term). Live verification on A100 comparing `enable_sidecar=True` vs `enable_sidecar=False` confirmed bit-for-bit logit equality across all four checked utterances:

| Record ID | Language | Exact Tensor Equal | `max \|Δlogit\|` | BPB (BLT Only) | BPB (With Sidecar) | `ΔBPB` |
|---|---|---:|---:|---:|---:|---:|
| `REC-001` | `id` | `True` | `0.0` | `1.678997` | `1.678997` | `0.0` |
| `REC-002` | `en` | `True` | `0.0` | `0.977334` | `0.977334` | `0.0` |
| `REC-003` | `id` | `True` | `0.0` | `2.475279` | `2.475279` | `0.0` |
| `REC-004` | `en` | `True` | `0.0` | `1.553478` | `1.553478` | `0.0` |

Across all `24` pilot utterances, native official BLT-1B byte modeling achieves **`1.4741 bpb`** overall (`1.7886 bpb` / `1.2398 nats` Indonesian; `1.1596 bpb` / `0.8037 nats` English), compared to ~`4.24 bpb` for E2's from-scratch 38.1K-parameter CPU CNN.

---

## 3. Native Official BLT-1B Entropy Patching Diagnostics (H1)

Official `facebook/blt-entropy` (`PatchingModeEnum.entropy`, global threshold `1.335442`, `max_patch_length = None`, `realtime_patching = True`) produces a stark cross-lingual patch-granularity asymmetry on the 24 pilot utterances (without any artificial quantile normalization):

| Metric | Indonesian (`id`, `n=12`) | English (`en`, `n=12`) | Ratio / Comparison |
|---|---:|---:|---|
| Mean UTF-8 bytes | `112.92` | `101.50` | `1.11×` (ID/EN) |
| Total patches | `885` | `341` | `2.595×` more patches for ID |
| Mean patches / utterance | `73.75` | `28.42` | `2.595×` (ID/EN) |
| Mean bytes / patch | `1.558` | `3.642` | `2.338×` longer patches in EN |
| Median / p90 / Max bytes / patch | `1.0` / `3.0` / `8` | `3.0` / `8.0` / `24` | `639/885` (`72.2%`) of ID patches are 1-byte vs `108/341` (`31.7%`) in EN |
| Mean patcher entropy | `1.7417` | `0.8825` | ID mean entropy exceeds global threshold `1.3354` |
| Mean byte NLL / BPB | `1.2398 nats` / `1.7886 bpb` | `0.8037 nats` / `1.1596 bpb` | `+0.6290 bpb` higher for ID |

**H1 interpretation:** Native BLT-1B's global entropy threshold (`1.3354`) falls well below Indonesian's mean entropy (`1.7417`) and well above English's (`0.8825`), collapsing `72.2%` of Indonesian patches into 1-byte segments (`2.595×` patch-count inflation). This establishes a concrete cross-lingual compute-allocation asymmetry in official pretrained BLT-1B. Because E3 preserves BLT's native patcher unmodified, whether language-conditioned patching improves morphological or syntactic alignment remains untested pending Experiment A.

---

## 4. Four-Condition 6-Fold LOSO Comparison (`A`, `B`, `C`, `D`)

All trainable sidecars use the fixed pre-registered configuration (`d_proj_in = 64`, `d_l1_shared = 32`, `d_l1_specific = 32`, `d_prop = 32`, `d_prag = 32`, `ema_tau = 0.99`, `epochs = 50`, `lr = 2e-3`, `weight_decay = 1e-2`, `lambda_kd = 0.0`, `lambda_hier = 0.5` for C/D and `0.0` for B, `alpha_content = 1.0`, `beta_pragmatic = 1.0`, `gamma_reg = 0.2`, `seed = 42`).

### 4.1 Propositional Retrieval (9 Exact Pairs, 5 Propositions, Fixed 9-Candidate Bank)

| Condition | Trainable Params | R@1 | R@5 | MRR | Shuffled Ctrl MRR | Pos / Neg Cosine | Val EMA `P1` / `P2` Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_BLT_Frozen` | `0` | **`1.000`** | **`1.000`** | **`1.000`** | `0.721` | `0.465 / 0.441` | N/A |
| `B_BLT_LC` (no hierarchy) | `187,888` | `0.333` | `0.889` | `0.527` | `0.315` | `0.309 / -0.020` | `1.975 / 2.116` |
| `C_BLT_LC_H` (full EMA LC-HBLT) | `187,888` | `0.556` | `0.778` | `0.667` | `0.182` | `0.436 / -0.001` | `0.497 / 0.713` |
| `D_BLT_LC_H_SharedOnly` | `167,816` | `0.556` | `1.000` | `0.750` | `0.593` | `0.422 / 0.041` | `0.456 / 0.856` |

### 4.2 Pragmatic Preservation (Out-of-Fold LOSO, Training-Only Class Support `>= 2`)

| Condition | Directness Acc / Macro-F1 (Cov, Ctrl Acc) | Register Acc / Macro-F1 (Cov, Ctrl Acc) | Social Rel. Acc / Macro-F1 (Cov, Ctrl Acc) |
|---|---|---|---|
| `A_BLT_Frozen` | `0.750` / `0.750` (`1.00`, `0.667`) | `0.708` / `0.553` (`1.00`, `0.250`) | `0.750` / `0.543` (`1.00`, `0.500`) |
| `B_BLT_LC` | `0.750` / `0.748` (`1.00`, `0.542`) | `0.708` / `0.549` (`1.00`, `0.333`) | `0.950` / `0.949`* (`0.833`, `0.300`) |
| `C_BLT_LC_H` | `0.667` / `0.657` (`1.00`, `0.458`) | `0.750` / `0.570` (`1.00`, `0.417`) | `0.900` / `0.916`* (`0.833`, `0.450`) |
| `D_BLT_LC_H_SharedOnly` | `0.750` / `0.750` (`1.00`, `0.500`) | **`0.792` / `0.729`** (`1.00`, `0.333`) | `0.750` / `0.539` (`1.00`, `0.625`) |

*\*Critical coverage-comparability caveat:* For `social_relationship_verified`, per-language heads in `B_BLT_LC` and `C_BLT_LC_H` evaluate `20/24` utterances (`coverage = 0.833`) because the rare class `unfamiliar` has only `lang_train_count = 1 < 2` in held-out folds `SCN-003` (`REC-009`, `REC-010`) and `SCN-005` (`REC-017`, `REC-018`). Excluding `unfamiliar` reduces those two conditions to a binary `peer` vs `superior` evaluation (`peer F1 = 0.957`, `superior F1 = 0.875–0.941`), which is **not directly comparable** to the 100%-coverage 3-class evaluation in `A_BLT_Frozen` (`unfamiliar F1 = 0.000`, `peer 0.923`, `superior 0.706`) and `D_BLT_LC_H_SharedOnly` (`unfamiliar F1 = 0.000`, `peer 0.880`, `superior 0.737`).

### 4.3 Per-Class Register F1 Breakdown (100% Coverage Across All Conditions)

| Condition | `casual` F1 | `formal` F1 | `neutral` F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| `A_BLT_Frozen` | `0.8421` | `0.8182` | `0.0000` | `0.5534` |
| `B_BLT_LC` | `0.7368` | `0.9091` | `0.0000` | `0.5486` |
| `C_BLT_LC_H` | `0.8000` | `0.9091` | `0.0000` | `0.5697` |
| `D_BLT_LC_H_SharedOnly` | `0.8421` | `0.9000` | **`0.4444`** | **`0.7288`** |

Representation separation (`z_proposition` vs `z_pragmatic` OOF cross-correlation): `B_BLT_LC` `mean_abs_cross_corr = 0.1352` (`Frobenius = 5.376`); `C_BLT_LC_H` `mean_abs_cross_corr = 0.1538` (`Frobenius = 6.113`).

---

## 5. Candid Scientific Assessment & Hypothesis Verdicts (H1–H4)

1. **Small-sample overfitting dominates raw trainable-sidecar retrieval (`A` vs `B/C/D`):** Frozen `facebook/blt-1b` (`A_BLT_Frozen`) already achieves `1.000` proposition-level R@1 and MRR on this 9-candidate bank (though with a narrow positive–negative cosine gap of `0.465 vs 0.441` and a high shuffled control MRR of `0.721`). Training a `168K–188K`-parameter nonlinear sidecar from scratch on only `7–8` training exact pairs per fold widens the positive–negative cosine separation (`0.436 vs -0.001` in `C`), but degrades out-of-scenario retrieval ranking (`MRR = 0.527–0.750` vs `1.000`).
2. **H1 (Predictability–abstraction mismatch — diagnostic evidence only; core hypothesis unvalidated):** E3 documents a concrete `2.595×` patch-count and `2.338×` bytes-per-patch asymmetry in native pretrained `facebook/blt-1b` (`72.2%` 1-byte Indonesian patches vs `31.7%` English). Because BLT's native patcher is kept frozen, linguistic boundary alignment remains untested pending Experiment A.
3. **H2 (Pragmatic divergence — NOT supported at `n = 24`):** Splitting `20` training utterances per fold into separate language-specific pragmatic heads (`B`, `C`) hurts rare-class generalization compared to cross-lingual pooling (`D_BLT_LC_H_SharedOnly`). On full-coverage `register_verified`, `D` achieves **`0.7288` Macro-F1** (recovering `neutral F1 = 0.4444`), outperforming both `A_BLT_Frozen` (`0.5534`) and `C_BLT_LC_H` (`0.5697`, `neutral F1 = 0.0000`). On `directness`, `D` (`0.750`) also beats `C` (`0.657`). On `social_relationship_verified`, `B`/`C` lose `16.7%` coverage due to per-language class starvation.
4. **H3 (Selective sharing vs forced sharing — NOT supported at `n = 24`):** Against the matched shared-only ablation (`D_BLT_LC_H_SharedOnly`), the language-specific sidecar (`C_BLT_LC_H`) trails on retrieval (`MRR 0.667` vs `0.750`), directness (`0.657` vs `0.750`), and full-coverage register (`0.570` vs `0.729`). At this tiny pilot scale, pooling cross-lingual supervision outperforms language-specific branching.
5. **H4 (EMA hierarchical predictive representations — preliminary positive ablation effect within trainable sidecars):** Comparing `C_BLT_LC_H` directly against its exact non-hierarchical ablation `B_BLT_LC` (identical `187,888` parameters and identical FiLM language conditioning), adding the EMA target encoder ($\tau = 0.99$) and causal predictors $P_1, P_2$ improves proposition retrieval **`R@1` from `0.333` to `0.556`** and **`MRR` from `0.527` to `0.667`** (`+0.140` MRR, while shuffled control MRR drops from `0.315` to `0.182`), reduces held-out EMA prediction losses (`P1: 1.975 -> 0.497`, `P2: 2.116 -> 0.713`), and nudges register Macro-F1 from `0.549` to `0.570` (with a trade-off on directness `0.748 -> 0.657`). Furthermore, combining EMA hierarchy with shared pooling (`D`) improves full-coverage register Macro-F1 over frozen BLT-1B (`0.729` vs `0.553`) while keeping `ΔBPB = 0.0`.

---

## 6. Separation of E1, E2, and E3 & Remaining Limitations

- **E1 (`outputs/experiments/blt1b_pilot/`):** Frozen official `facebook/blt-1b` mean-pooled features + linear/Ridge probes (`C0/C1/C2`).
- **E2 (`outputs/experiments/lc_hblt_pilot/`):** From-scratch `38,128`-parameter CPU LC-HBLT proof-of-concept with bigram-surprisal proxy patcher (`~4.24 bpb`).
- **E3 (`outputs/experiments/blt_lc_hblt/`):** Frozen official `facebook/blt-1b` (`1.4741 bpb`, `ΔBPB = 0.0`) + trainable `168K–188K`-parameter LC-HBLT sidecar with EMA target encoder and native BLT entropy patching.

**Key limitations:** (1) `n = 24` utterances (`9` exact pairs across `5` propositions) is severely underpowered for training `168K–188K`-parameter adapters and cannot support statistical significance; (2) single-researcher labels (`human_reviewed_single`), `0` independently adjudicated pairs; (3) no external conversational context metadata, so pragmatic evaluation tests language conditioning rather than full context conditioning; (4) Experiment A (structural boundary stress testing), larger-scale multi-annotator corpora, and Experiment D (causal interchange validation) remain pending.
