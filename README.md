# Parkinson's AI Drug Discovery Pipeline

Machine-learning assisted screening of potential inhibitors against Parkinson's disease pathways. The app combines RDKit feature extraction, Random Forest target prediction, ADMET/toxicity checks, and optional AutoDock Vina docking.

## Features

- Streamlit interface for single-molecule and CSV batch screening
- RDKit Morgan fingerprint and ADMET descriptor extraction
- Multiclass Random Forest target prediction across Parkinson's-relevant pathways
- PAINS, Lipinski, BBB, and GI absorption checks
- Optional AutoDock Vina docking workflow
- Model metadata and validation report with random and scaffold holdout metrics

## Project Layout

```text
src/                         Streamlit application
scripts/                     Model training scripts
models/                      Runtime model and metadata
data/                        Training, processed, candidate, and leaderboard CSV files
docking/receptors/           Receptor PDB/PDBQT structures
docking/ligands/             Ligand and benchmark structures
docking/libraries/           MAO-B 3D ligand library
docs/model_reports/          Model validation reports
docs/screening_reports/      Example screening reports
docs/figures/                Project figures
```

## Setup

Use a fresh virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run The App

```bash
python -m streamlit run src/app.py
```

On Windows, you can also double-click:

```text
Run_Parkinsons_App.bat
```

The app opens at:

```text
http://localhost:8501
```

## Runtime Notes

- The included runtime classifier expects 2,056 inputs: 2,048 Morgan fingerprint bits plus 8 ADMET descriptors.
- The runtime classifier exposes nine ML classes, including GLP-1R.
- Training metadata is stored in `models/parkinsons_rf_model_metadata.json`.
- The model report is stored in `docs/model_reports/multiclass_2056_training_report.txt`.
- Curated benchmark anchors are included once in training as positive controls, so anchor checks are fit sanity checks rather than independent validation.
- Random Forest probabilities are tree-vote fractions, not calibrated clinical probabilities.

## Retrain The Model

```bash
python scripts/train_multiclass_model.py --replace
```

This rebuilds the multiclass model, writes `docs/model_reports/multiclass_2056_training_report.txt`, and replaces `models/parkinsons_rf_model.pkl` after creating a local backup. Backup model files are ignored by Git.

## Optional Docking Setup

Docking requires an AutoDock Vina executable. Download the correct binary for your OS, rename it to `vina.exe` on Windows or `vina` on Linux/macOS, and place it in the project root or `bin/`.

The Vina binary is intentionally ignored by Git.

## Security Notes

- No API keys or secrets are required for the core app.
- Do not commit `.env`, `.streamlit/secrets.toml`, logs, local Vina binaries, or generated model backups.
- The app loads a local pickle model from `models/parkinsons_rf_model.pkl`; do not replace it with model files from untrusted sources.

## Disclaimer

This project is for computational screening and educational research. Predictions and docking scores are computational estimates and require experimental validation before any biomedical interpretation.
