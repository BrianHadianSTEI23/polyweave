# PolyWeave Notebooks

- [`polyweave_e1_blt1b_colab_a100.ipynb`](polyweave_e1_blt1b_colab_a100.ipynb): Self-contained Jupyter notebook for running **Experiment E1 (Frozen Official Meta BLT-1B Representational Separation Pilot)** on **Google Colab Pro (NVIDIA A100 GPU)** or via VS Code connected to a Colab A100 runtime.

## Quick Launch in Google Colab

1. Ensure your Hugging Face account has approved access to both official Meta gated repositories:
   - https://huggingface.co/facebook/blt-1b
   - https://huggingface.co/facebook/blt-entropy
2. Open the notebook directly in Google Colab from GitHub:
   - `https://colab.research.google.com/github/BrianHadianSTEI23/polyweave/blob/main/notebooks/polyweave_e1_blt1b_colab_a100.ipynb`
3. In Colab: select **Runtime → Change runtime type → A100 GPU**, add your `HF_TOKEN` under **Secrets** (key icon in the left sidebar — never hardcode tokens in notebook cells), and run cells top-to-bottom.
4. Download the generated `polyweave_e1_colab_outputs.zip` archive at the end of the notebook and extract its files into `outputs/experiments/blt1b_pilot/`.
