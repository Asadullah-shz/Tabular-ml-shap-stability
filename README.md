# Explainable ML for Tabular Classification — Research Pipeline

This project refactors the Adult Income classification experiment into a modular, reproducible Python pipeline covering:
- Data loading (from ZIP archive or direct CSVs)
- Dataset and leakage audit (missing values, duplicates, exact train/test overlap)
- Preprocessing and 5-classifier pipeline (Logistic Regression, Decision Tree, Random Forest, XGBoost, MLP)
- Repeated Stratified Cross-Validation on training data only
- Untouched hold-out test evaluation using the best CV model (selected by ROC-AUC)
- Publication-ready figures (CV comparison, ROC/PR curves, etc.)

> **Note:** Running code does not guarantee a publishable paper. Publication still requires a defensible research gap, literature review, careful interpretation, and reproducibility checks. Adult Income is an old demographic dataset; fairness results are exploratory and not for high-stakes real-world decisions.

## Project Structure

- `config.py`: Centralized paths, hyperparameters, random seed, and CV settings.
- `src/data_loader.py`: Handles ZIP extraction and CSV loading/validation.
- `src/audit.py`: Runs data quality checks and saves `dataset_audit.json`.
- `src/modeling.py`: Builds the `ColumnTransformer` preprocessor and model pipelines.
- `src/evaluation.py`: Executes repeated stratified CV, saves fold/summary scores, and evaluates the winning model on the hold-out test set.
- `src/visualization.py`: Generates and saves evaluation plots (bar charts, ROC/PR curves).
- `main.py`: Orchestrates the end-to-end pipeline.

## Setup & Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Update paths in `config.py`:
   - Set `USE_DIRECT_CSV = True` and point `TRAIN_CSV` / `TEST_CSV` to your local CSV files, **OR**
   - Set `USE_DIRECT_CSV = False` and point `PROJECT_ZIP` to your zip archive.

## How to Run

Execute the full pipeline from the project root:
```bash
python main.py
```

All outputs (JSON audits, CSV metric tables, and PNG figures) will be saved to the directory specified by `OUTPUT_DIR` in `config.py` (default: `./research_outputs`).

## Expected Baseline Results (Adult Income)
Based on the initial notebook run (`2x5` Repeated Stratified CV, `SEED=42`):
- **Selected Model (by CV ROC-AUC):** XGBoost (`0.9288 ± 0.0026`)
- **Hold-out Test ROC-AUC:** `0.9272`
- **Hold-out Test PR-AUC:** `0.8251`
- **Hold-out Test Accuracy:** `0.8733`
- **Hold-out Test F1-Score:** `0.7079`
