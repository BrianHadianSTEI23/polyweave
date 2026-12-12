# PolyWeave (`polyweave`)

**Language-Conditioned Hierarchical Byte Latent Modeling: Preserving Shared Communicative Content and Language-Specific Pragmatic Representations**

*Shared byte substrate. Context-specific linguistic meaning.*

- **Canonical Repository:** https://github.com/BrianHadianSTEI23/polyweave
- **Target GitHub Pages URL:** https://brianhadianstei23.github.io/polyweave/ *(requires enabling GitHub Actions as the Pages source; remote deployment not yet verified)*

> **Project Status:** Research proposal, architectural specification (`LC-HBLT`), experimental protocol, IEEE LaTeX proposal paper, static GitHub Pages website, and CPU-compatible dataset validation infrastructure. **No model-level training runs or empirical experiments have yet been executed, and no hypotheses (`H1`–`H4`) are claimed to be confirmed.**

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

| ID | Hypothesis (All Falsifiable & Untested) | Primary Experimental Test |
| :--- | :--- | :--- |
| **H1** | **Predictability–Abstraction Mismatch:** Entropy-based patching may fail to allocate computation proportionally to low-entropy grammatical structures or long-range dependencies. | Experiment A (scale/FLOPs controlled) |
| **H2** | **Pragmatic Divergence:** Equivalent propositions require divergent pragmatic realizations across Indonesian and English contexts; fully shared representations risk negative transfer. | Experiments B & C |
| **H3** | **Selective Representation Sharing:** Shared 256-byte primitives + language-conditioned local encoders/patchers + factorized higher latents preserve propositional transfer while retaining pragmatic fidelity. | Experiments C & D |
| **H4** | **Hierarchical Predictive Advantage:** Multi-scale predictive objectives improve compositional and longer-range generalization over a flat language-conditioned BLT. | Experiments A & C (Ablation D) |

Full formal statements and falsification criteria: [docs/hypotheses.md](docs/hypotheses.md).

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
| **Experiment A** | BLT structural stress testing (morphology, long-range syntax, negation scope, nesting, patch density vs. importance) | Documented design only (not executed) |
| **Experiment B** | Indonesian–English pragmatic divergence across 6 factorial axes with multiple acceptable realizations | Schema with strict input typing, 24-record **provisional seed**, blank annotation/adjudication CSVs, strict pair-level `L_content` eligibility gate (`0/12` seed pairs eligible), and 31 CPU tests implemented; **native adjudication pending** |
| **Experiment C** | Compute-matched comparison of 6 architectures (fully shared BLT → LC-HBLT) + Ablations A–F | Documented design only (not executed) |
| **Experiment D** | Fail-closed causal interchange validation on $z_{\mathrm{proposition}}^{(2)}$ vs. $z_{\mathrm{pragmatic}, l, c}^{(2)}$ with matched controls | **Blocked** pending trained checkpoints & adjudicated pairs |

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
│   └── build/paper.pdf                           # Compiled 9-page IEEE proposal PDF
├── website/assets/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/                                   # Vector SVG architecture & pipeline diagrams
└── outputs/
    ├── README.md
    └── seed_dataset_summary.json                 # Descriptive summary of provisional seed
```

---

## 6. Reproduction (CPU-Only, No GPU Required)

Core validation and splitting modules require only **Python 3.10+ standard library** (no PyTorch, CUDA, or foundation model weights required). Optional test runner: `pytest` (installed in `/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv`).

```bash
# 1. Validate provisional JSONL dataset, UTF-8 multibyte byte offsets, pair integrity, and zero-leakage splits
python3 scripts/validate_dataset.py --check-splits

# 2. Generate descriptive dataset summary (and optionally re-export blank CSV annotation worksheets)
python3 scripts/summarize_dataset.py --json-out outputs/seed_dataset_summary.json

# 3. Run full automated unit-test suite (31 tests)
/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python -m pytest -v

# 4. (Optional) Recompile the IEEE LaTeX proposal PDF
cd paper && mkdir -p build
pdflatex -interaction=nonstopmode -output-directory=build main.tex
BIBINPUTS=. BSTINPUTS=. bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf build/paper.pdf
```

### Local Website Preview & GitHub Pages Deployment

```bash
python3 -m http.server 8000
# Open http://localhost:8000/index.html
```

A minimal GitHub Actions deployment workflow is provided at `.github/workflows/pages.yml` using the official GitHub Pages actions (`actions/configure-pages`, `actions/upload-pages-artifact`, `actions/deploy-pages`). To publish the static site at `https://brianhadianstei23.github.io/polyweave/`, enable **Settings → Pages → Build and deployment → Source: GitHub Actions** in the GitHub repository settings (remote deployment has not yet been verified).

---

## 7. Limitations & Epistemic Caveats

- All 24 records in `data/seed/id_en_pragmatic_seed.jsonl` are explicitly labeled `synthetic_provisional` and **must not** be used as validated linguistic ground truth.
- External baselines (`BLT`, `H-Net`, `HiLP`, `H-JEPA`) are cited from their published papers/preprints; none have been trained or reproduced inside this repository.
- Local development hardware (CPU + 4 GiB RTX 3050 Laptop GPU) supports CPU validation infrastructure and small diagnostic prototyping, but not full-scale BLT or LC-HBLT pretraining. See [docs/limitations.md](docs/limitations.md) and [docs/ethics.md](docs/ethics.md).
