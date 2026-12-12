# IEEE Research Proposal Paper (`PolyWeave` / `LC-HBLT`)

**Title:** *Language-Conditioned Hierarchical Byte Latent Modeling: Preserving Shared Communicative Content and Language-Specific Pragmatic Representations*  
**Author:** Brian Hadian  
**Format:** Official `IEEEtran` (`\documentclass[conference]{IEEEtran}`)  
**Status:** Research proposal and experimental methodology manuscript — **no model-level empirical results are claimed or reported.**

## Directory Contents
- `main.tex` — Top-level IEEE conference manuscript
- `references.bib` — Verified BibTeX bibliography distinguishing peer-reviewed venues from preprints
- `sections/` — Modular LaTeX sections covering all required proposal components
- `figures/` — Vector PDF figures exported directly from `website/assets/images/*.svg`
- `IEEEtran.cls`, `IEEEtran.bst` — Unmodified IEEEtran class and bibliography style
- `build/paper.pdf` — Compiled PDF artifact (when built)

## Reproducible Build Commands

From the repository root:

```bash
# 1. (Optional) Re-export SVG diagrams to vector PDF
for f in fig1_lc_hblt_architecture fig2_selective_sharing fig3_experimental_pipeline; do
  inkscape "website/assets/images/${f}.svg" --export-type=pdf --export-filename="paper/figures/${f}.pdf"
done

# 2. Compile IEEE PDF via pdflatex + bibtex
mkdir -p paper/build
cd paper
pdflatex -interaction=nonstopmode -output-directory=build main.tex
BIBINPUTS=. BSTINPUTS=. bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf build/paper.pdf
```
