# PolyWeave Notebooks — Option B (Local VS Code + Google Colab Pro A100)

- [`polyweave_e1_blt1b_colab_a100.ipynb`](polyweave_e1_blt1b_colab_a100.ipynb): Runs **Experiment E1 (Frozen Official Meta BLT-1B Representational Separation Pilot)** on a **Google Colab Pro NVIDIA A100 GPU**, while keeping **all secrets and final artifacts strictly on your local machine**.

## Option B Workflow (Local VS Code Connected to Colab A100)

The official **Google Colab VS Code extension (`google.colab`)** is installed in your local VS Code.

1. **Wait for Meta Gated-Access Approval:** Confirm both repos show access granted (not "awaiting review"):
   - https://huggingface.co/facebook/blt-1b
   - https://huggingface.co/facebook/blt-entropy
2. **Open the Local Notebook in VS Code:**
   - Open `notebooks/polyweave_e1_blt1b_colab_a100.ipynb` inside `/home/brian-hadian/vs-code-data/Python/polyweave`.
   - Click **Select Kernel** (top right) → **Colab** → sign in with your Google Colab Pro account → **New Colab Server** → choose **A100 GPU**.
3. **Run Cells 1–8 Top-to-Bottom:**
   - In **Cell 3**, paste your local Hugging Face token at the `getpass` prompt (kept strictly in memory on the ephemeral runtime; never saved to Colab Secrets, `.ipynb`, or Git; wiped automatically by Cell 8).
   - **Cells 5–7** run frozen official `facebook/blt-1b` + `facebook/blt-entropy` (`bf16`, batch size `1`), extract `global_transformer` + `local_encoder` representations, and execute **E1 (`C0`, `C1`, `C2` + shuffled controls)** over your validated `data/annotation/researcher_annotated_pilot.jsonl`.
   - **Cell 8** emits a SHA-256-verified compressed artifact bundle directly into the local notebook cell output and wipes the ephemeral HF token from the Colab VM.
4. **Save the Notebook in VS Code (`Ctrl+S`), then Extract Artifacts Locally:**
   ```bash
   python3 scripts/import_colab_outputs.py \
     --from-notebook notebooks/polyweave_e1_blt1b_colab_a100.ipynb \
     --clean-notebook-outputs
   ```
   This verifies every SHA-256 checksum, writes `inference_benchmark.json`, `extracted_representations.npz`, and `experiment_results.json` into `outputs/experiments/blt1b_pilot/` on your local machine, and strips the raw base64 block from the `.ipynb` so Git stays clean.
