# PolyWeave (`polyweave`)

**Language-Conditioned Hierarchical Byte Latent Modeling: Preserving Shared Communicative Content and Language-Specific Pragmatic Representations**

*Shared byte substrate. Context-specific linguistic meaning.*

- **Canonical Repository:** https://github.com/BrianHadianSTEI23/polyweave
- **Live GitHub Pages URL:** https://brianhadianstei23.github.io/polyweave/ *(GitHub Actions Pages deployment workflow verified succeeding on `main`)*

> **Project Status:** Architectural specification (`LC-HBLT`), four-stage experimental protocol, validated CPU dataset infrastructure (53 automated unit tests), IEEE LaTeX manuscript (`paper/build/paper.pdf`), live GitHub Pages site, and **two bounded single-researcher empirical pilots (`E1` & `E2`)** on 24 Indonesian–English utterances (`human_reviewed_single`; 9 exact pairs across 5 propositions; `0/12` independently adjudicated pairs):
> - **Completed:** **E1** (frozen official Meta `facebook/blt-1b` + `facebook/blt-entropy` inference on external Colab A100 followed by local CPU 6-fold LOSO proposition-level evaluation), **E2** (trainable `38,128`-parameter LC-HBLT CPU proof-of-concept and four-variant LOSO comparison), researcher-annotated pilot dataset & validation, and IEEE paper + GitHub Pages updates.
> - **Still Pending:** Independent multi-annotator adjudication (`0/12` canonical pairs), full-scale LC-HBLT training, Experiment A (proper linguistic structural & patch-boundary stress testing), Experiment C (larger scale-matched controlled training), Experiment D (causal interchange validation), and general multilingual / statistical significance validation. **No hypothesis (`H1`–`H4`) is claimed to be conclusively confirmed.**

---

## 1. Motivation & Research Direction

PolyWeave investigates whether multilingual byte-level language modeling benefits from separating reusable low-level UTF-8 byte computation from language-conditioned linguistic interpretation and selectively shared higher-level representations. The research integrates three directions—initially studied on **Indonesian (`id`)** and **English (`en`)**:

1. **Byte Latent Transformer (BLT)** dynamic entropy-based byte patching (Pagnoni et al., ACL 2025), noting that BLT's byte → patch → global pipeline forms a *computational* hierarchy rather than a proven linguistic abstraction hierarchy.
2. **Hierarchical predictive representation learning** inspired by **H-JEPA** (Zhang et al., arXiv:2610.06805), transferred cautiously to language without assuming isomorphism between continuous visual world models and discrete linguistic/pragmatic structure.
3. **Selective cross-lingual representation sharing**, motivated by multilingual negative interference and cross-cultural pragmatics: equivalent propositions across Indonesian and English diverge systematically in register, honorifics, directness, mitigation, and social framing.

Neighboring architectures—**H-Net** (Hwang, Wang, & Gu, ICLR 2026; content- and context-dependent multi-stage dynamic chunking learned jointly with the model), **HiLP** (Shi et al., arXiv:2608.05806; auxiliary hierarchical latent prediction), and **Zhang et al.** (EMNLP 2026; orthographic vs. romanized/IPA multilingual pretraining)—establish that hierarchical chunking, latent prediction, or cross-script input equalization alone is insufficient novelty. Complementarily, **Nasim et al.** (Findings of EMNLP 2026) and **Liu, Yang, & Wang** (ACL 2026) motivate PolyWeave's pragmatic focus by documenting weak implicit pragmatic adaptation and cultural-distance transfer bottlenecks in multilingual LMs (without demonstrating an architectural deficiency of BLT). PolyWeave specifically targets the interaction among shared byte primitives, language-conditioned local interpretation, multi-horizon latent prediction, selective propositional alignment, and causal preservation of pragmatic representations.

---

## 2. Central Hypothesis & Falsifiable Sub-Hypotheses

> **Central Hypothesis:** Multilingual language models should not necessarily force all equivalent communicative content into a completely shared representation. They should share genuinely transferable information while retaining language- and context-conditioned information needed to represent pragmatic and sociolinguistic distinctions.

| ID | Hypothesis (All Falsifiable) | Bounded Pilot Status (`E1` & `E2`, `n=24`) | Full-Scale Test |
| :--- | :--- | :--- | :--- |
| **H1** | **Predictability–Abstraction Mismatch:** Entropy-based patching may fail to allocate computation proportionally to low-entropy grammatical structures or long-range dependencies. | **Language-conditioned patch calibration demonstrates a preliminary mechanism-level effect; the core predictability–abstraction mismatch hypothesis remains unvalidated pending structural and linguistic boundary evaluation.** | Experiment A (pending) |
| **H2** | **Pragmatic Divergence:** Equivalent propositions require divergent pragmatic realizations across Indonesian and English contexts; fully shared representations risk negative transfer. | **Not supported in E2 from-scratch** (`LC-HBLT` register `0.375` < `ByteFlat` `0.500` and below `0.458` shuffled ctrl); mixed/exploratory signal in frozen E1 (`C0` `0.417` vs `C2` `0.667`). | Experiments B & C (pending) |
| **H3** | **Selective Representation Sharing:** Shared 256-byte primitives + language-conditioned local encoders/patchers + factorized higher latents preserve propositional transfer while retaining pragmatic fidelity. | **Preliminary retrieval advantage** (`LC-HBLT` MRR `0.657` vs `ByteFlat` `0.278`), **inconclusive overall** due to pragmatic/`bpb` trade-offs and unexecuted causal validation. | Experiments C & D (pending) |
| **H4** | **Hierarchical Predictive Advantage:** Multi-scale predictive objectives improve compositional and longer-range generalization over a flat language-conditioned BLT. | **Not supported overall:** weak ablation gain over `LC-HBLT-NoHier` (held-out `bpb` `4.237` vs `4.308` in 5/6 folds; MRR `0.657` vs `0.578`), but outperformed by `ByteFlat` on `bpb` (`3.988`). | Experiments A & C (pending) |

Full formal statements, pilot evidence, and falsification criteria: [docs/hypotheses.md](docs/hypotheses.md) · [E1 Report](outputs/experiments/blt1b_pilot/research_report.md) · [E2 Report](outputs/experiments/lc_hblt_pilot/research_report.md).

---

## 3. Proposed Architecture: LC-HBLT

- **Level 0 (Shared Bytes, Language-Conditioned Interpretation):** Shared 256-byte UTF-8 embedding table + language-conditioned local adapters and language-conditioned dynamic patching. Explicitly rejects equating identical UTF-8 byte values with shared phonemes, morphemes, or meanings.
- **Level 1 (Linguistic Composition):** Factorized intermediate latent $z_l^{(1)} = [z_{\mathrm{shared}}^{(1)}, z_{\mathrm{specific}, l}^{(1)}]$ targeting morphology, phrase composition, and language-specific grammar without forced cross-lingual collapse.
- **Level 2 (Communicative Abstraction):** Factorized global latent $z_l^{(2)} = [z_{\mathrm{proposition}}^{(2)}, z_{\mathrm{pragmatic}, l, c}^{(2)}]$ conditioned on both language $l$ and conversational context $c$ (register, social relationship, imposition, domain), avoiding conflating language identity with culture.
- **Objectives:** Proposed composite objective $L_{\mathrm{total}} = L_{\mathrm{byte\_AR}} + L_{\mathrm{hierarchical}} + \alpha L_{\mathrm{content}} + \beta L_{\mathrm{pragmatic}} + \gamma L_{\mathrm{regularization}}$, with stop-gradient EMA target encoders, VICReg-style anti-collapse regularization, and selective $L_{\mathrm{content}}$ strictly gated to independently human-adjudicated propositionally equivalent pairs.

Full architectural specification and BLT integration roadmap: [docs/architecture.md](docs/architecture.md).

---

## 4. Experimental Program & Epistemic Status

| Stage | Scope | Current Status |
| :--- | :--- | :--- |
| **Pilot E1 (Completed)** | Frozen official Meta `facebook/blt-1b` + `facebook/blt-entropy` on external Colab A100 (`26,441.55 MiB` VRAM) + local CPU 6-fold LOSO proposition-level evaluation (`C0`/`C1`/`C2`) | **Completed (single-researcher pilot, `n=24`)** — see [outputs/experiments/blt1b_pilot/research_report.md](outputs/experiments/blt1b_pilot/research_report.md) |
| **Pilot E2 (Completed)** | Minimal trainable `38,128`-parameter LC-HBLT CPU proof-of-concept vs. `ByteFlat`, `LC-HBLT-SharedPatch`, and `LC-HBLT-NoHier` across 6 LOSO folds | **Completed (small-scale CPU pilot, `n=24`)** — see [outputs/experiments/lc_hblt_pilot/research_report.md](outputs/experiments/lc_hblt_pilot/research_report.md) |
| **Experiment A** | Full linguistic structural and patch-boundary stress testing (morphology, long-range syntax, negation scope, nesting) | **Pending** (E1 telemetry + E2 bigram proxy do not substitute for Exp. A) |
| **Experiment B** | Indonesian–English pragmatic divergence across 6 factorial axes with independent multi-annotator adjudication | Schema, 24-record provisional seed, single-researcher pilot CSV/JSONL (`human_reviewed_single`), strict pair-level `L_content` gate (`0/12` canonical pairs eligible), and 53 CPU tests implemented; **independent multi-annotator adjudication pending** |
| **Experiment C** | Larger scale-matched controlled training of 6 architectures (fully shared BLT → LC-HBLT) + Ablations A–F | **Pending** (requires expanded adjudicated corpus & multi-GPU compute) |
| **Experiment D** | Fail-closed causal interchange validation on $z_{\mathrm{proposition}}^{(2)}$ vs. $z_{\mathrm{pragmatic}, l, c}^{(2)}$ with matched controls | **Blocked / Pending** awaiting scale-matched checkpoints & adjudicated pairs |

Full protocol, baselines, and ablations: [docs/experimental_protocol.md](docs/experimental_protocol.md).

---

## 5. Repository Layout

```text
polyweave/
├── README.md
├── CITATION.cff
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .nojekyll
├── .github/workflows/pages.yml                   # Minimal GitHub Actions workflow for root static Pages
├── index.html                                    # Responsive GitHub Pages research site
├── config/
│   ├── dataset.yaml                              # Controlled vocabularies & zero-leak split config
│   └── experiments.yaml                          # Experimental program & ablations specification
├── data/
│   ├── README.md
│   ├── seed/id_en_pragmatic_seed.jsonl           # 24 provisional ID-EN seed records (UNVALIDATED)
│   └── annotations/
│       ├── pragmatic_annotation_template.csv     # Blank native-speaker annotation worksheet
│       └── adjudication_template.csv             # Blank independent adjudication worksheet
├── docs/
│   ├── architecture.md
│   ├── hypotheses.md
│   ├── experimental_protocol.md
│   ├── related_work.md
│   ├── dataset_card.md
│   ├── annotation_guidelines.md
│   ├── ethics.md
│   └── limitations.md
├── src/polyweave/
│   ├── __init__.py
│   ├── schema.py                                 # Dataclasses, enums, provenance tier guards
│   ├── utf8_alignment.py                         # Exact Unicode <-> UTF-8 byte-offset utilities
│   ├── dataset.py                                # JSONL loader, summary stats, CSV exporter
│   ├── splitting.py                              # Zero-leakage scenario-grouped splits & GroupKFold
│   └── validation.py                             # End-to-end schema, UTF-8, pair, & leakage validator
├── scripts/
│   ├── validate_dataset.py                       # CLI validator (Python stdlib only)
│   └── summarize_dataset.py                      # CLI summary & template exporter
├── tests/
│   ├── test_alignment_eligibility.py             # Pair-level L_content gate & negative controls
│   ├── test_schema.py                            # Schema, provenance, & strict JSON type checks
│   ├── test_utf8_alignment.py                    # Multibyte UTF-8 round-trip & span checks
│   ├── test_pair_integrity.py                    # ID-EN pair completeness & metadata consistency
│   └── test_splitting.py                         # Zero-leakage grouped & 4-fold GroupKFold splits
├── paper/
│   ├── main.tex                                  # IEEE conference research proposal
│   ├── references.bib                            # Verified BibTeX bibliography
│   ├── IEEEtran.cls / IEEEtran.bst
│   ├── sections/                                 # Modular proposal sections
│   ├── figures/                                  # Vector PDF figures exported from SVGs
│   └── build/paper.pdf                           # Compiled 11-page IEEE manuscript PDF
├── website/assets/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/                                   # Vector SVG architecture & pipeline diagrams
└── outputs/
    ├── README.md
    ├── seed_dataset_summary.json                 # Descriptive summary of provisional seed
    └── experiments/
        ├── blt1b_pilot/                          # Pilot E1: Frozen official Meta BLT-1B
        └── lc_hblt_pilot/                        # Pilot E2: 38.1K LC-HBLT CPU proof-of-concept
```

---

## 6. Reproduction (CPU-Only, No GPU Required)

Core validation and splitting modules require only **Python 3.10+ standard library** (no PyTorch or foundation model weights required). Experiment E2 and the full 53-test suite run on CPU in the dedicated project virtual environment (`torch`, `numpy`, `pytest`).

```bash
# 1. Validate provisional JSONL dataset, UTF-8 multibyte byte offsets, pair integrity, and zero-leakage splits
python3 scripts/validate_dataset.py --check-splits

# 2. Generate descriptive dataset summary (and optionally re-export blank CSV annotation worksheets)
python3 scripts/summarize_dataset.py --json-out outputs/seed_dataset_summary.json

# 3. Run full automated unit-test suite (53 tests)
python3 -m pytest -q

# 4. Reproduce Experiment E2 (38.1K LC-HBLT CPU proof-of-concept, seed 42)
python3 scripts/run_lc_hblt_pilot.py --seed 42 --epochs 40

# 5. (Optional) Recompile the IEEE LaTeX manuscript PDF (11 pages)
cd paper && mkdir -p build
pdflatex -interaction=nonstopmode -output-directory=build main.tex
(cd build && BIBINPUTS=..: BSTINPUTS=..: bibtex main)
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf build/paper.pdf
```

### Local Website Preview & GitHub Pages Deployment

```bash
python3 -m http.server 8000
# Open http://localhost:8000/index.html
```

The static site is deployed via `.github/workflows/pages.yml` (`actions/configure-pages`, `actions/upload-pages-artifact`, `actions/deploy-pages`) to `https://brianhadianstei23.github.io/polyweave/`; the GitHub Actions deployment workflow has been verified succeeding on `main`.

---

## 7. Limitations & Epistemic Caveats

- All 24 records in `data/seed/id_en_pragmatic_seed.jsonl` remain `synthetic_provisional`, and all 24 records in `data/annotation/researcher_annotated_pilot.jsonl` are `human_reviewed_single` (`0/12` independently adjudicated canonical pairs); no statistical significance or general multilingual conclusions are claimed.
- Official Meta `facebook/blt-1b` + `facebook/blt-entropy` were executed frozen in E1 on an external Colab A100 (`26,441.55 MiB` VRAM), which does not establish local RTX 3050 (`4,096 MiB` VRAM) compatibility. External architectures `H-Net`, `HiLP`, and `H-JEPA` are cited from published literature rather than reproduced locally.
- E2 (`38,128`-parameter CPU prototype on `12th Gen Intel(R) Core(TM) i5-12500H`) uses a training-fold bigram byte-surprisal proxy (not `facebook/blt-entropy`) and is not capacity-matched to BLT-1B. See [docs/limitations.md](docs/limitations.md) and [docs/ethics.md](docs/ethics.md).
