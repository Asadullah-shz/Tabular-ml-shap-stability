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


## 

![Research](\do
)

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



## Expected Baseline Results (Adult Income)

Based on the initial notebook run (`2x5` Repeated Stratified CV, `SEED=42`), **XGBoost** was selected as the baseline model (best CV ROC-AUC):

| Metric | Value |
| :--- | :---: |
| CV ROC-AUC (Mean ± SD) | `0.9288 ± 0.0026` |
| Hold-out ROC-AUC | `0.9272` |
| Hold-out PR-AUC | `0.8251` |
| Hold-out Accuracy | `0.8733` |
| Hold-out F1-Score | `0.7079` |


<div align="center">


<table width="100%">

<tr>



## Cross-validated ROC-AUC comparison
### 2x5 Repeated Stratified CV • Mean ± SD across 5 classifiers
<td  style="padding: 16px; border-radius: 12px;">



<img src="assets/fig1_cv_roc_auc.png" alt="CV ROC-AUC comparison" width="100%" />

</td>

</tr>

</table>


<br/>


<table width="100%">

<tr>



<td width="50%" bgcolor="transparent" style="padding: 14px;">

## CV Metrics Comparison


<img src="assets/fig2_cv_metrics.png" alt="CV metrics comparison" width="100%" />

</td>



<td width="50%"  style="padding: 14px;">

## Held-out Confusion Matrix (XGBoost)

<img src="assets/fig3_test_confusion_matrix.png" alt="Test confusion matrix" width="100%" />

</td>

</tr>

<tr>



<td width="50%"  style="padding: 14px;">

## Held-out ROC Curve

<img src="assets/fig4_test_roc.png" alt="Test ROC curve" width="100%" />

</td>



<td width="50%"  style="padding: 14px;">

## Held-out Precision-Recall Curve

<img src="assets/fig5_test_pr.png" alt="Test PR curve" width="100%" />

</td>

</tr>

<tr>



<td width="50%"  style="padding: 14px;">

## SHAP Summary (Beeswarm)

<img src="assets/fig6_shap_summary.png" alt="SHAP summary" width="100%" />

</td>




<td width="50%"  style="padding: 14px;">

## SHAP Global Importance

<img src="assets/fig7_shap_global_importance.png" alt="SHAP global importance" width="100%" />

</td>

</tr>

<tr>


<td width="50%" colspan="2"  style="padding: 14px; ">


## Calibration Curve (Held-out Test)

<img src="assets/fig8_calibration.png" alt="Calibration curve" width="65%" />

</td>

</tr>

</table>


</div>

## Generated Assets
The pipeline produces the following outputs in the `assets/` directory. Paths are relative to the project root:

### PNG Figures
- `assets/fig1_cv_roc_auc.png` — CV ROC-AUC comparison bar chart with 95% CIs
- `assets/fig2_cv_metrics.png` — Cross-validated metrics comparison (Precision, Recall, F1, ROC AUC, etc.)
- `assets/fig3_test_confusion_matrix.png` — Test set confusion matrix
- `assets/fig4_test_roc.png` — Test set ROC curve
- `assets/fig5_test_pr.png` — Test set Precision-Recall curve
- `assets/fig6_shap_summary.png` — SHAP summary (beeswarm) plot
- `assets/fig7_shap_global_importance.png` — SHAP global feature importance bar chart
- `assets/fig8_calibration.png` — Model calibration plot

### SVG Figures (vector, scale-invariant)
- `assets/fig1_cv_roc_auc.svg` — CV ROC-AUC comparison bar chart (vector version)
- `assets/fig2_cv_metrics.svg` — Cross-validated metrics comparison (vector version)
- `assets/fig4_test_roc.svg` — Test set ROC curve (vector version)
- `assets/fig5_test_pr.svg` — Test set Precision-Recall curve (vector version)

### JSON Files
- `assets/dataset_audit.json` — Dataset quality audit (missing values, duplicates, train/test overlap)
- `assets/final_holdout_metrics.json` — Final test set metrics for the selected model
- `assets/reproducibility_manifest.json` — Full run metadata (Python version, package versions, seeds, model config)

### CSV Files
- `assets/cross_validation_summary.csv` — Mean ± SD per model per metric across CV folds
- `assets/cross_validation_fold_scores.csv` — Per-fold metric values for all models
- `assets/final_holdout_metrics.csv` — Test metrics as a CSV row
- `assets/holdout_predictions_and_errors.csv` — Predictions with error flags (actual vs predicted, misclassification)
- `assets/feature_audit.csv` — Feature dtypes, train/test missing cell counts, unique value counts
- `assets/shap_fold1_ranking.csv` — Top-10 SHAP feature rankings (Fold 1)
- `assets/shap_fold2_ranking.csv` — Top-10 SHAP feature rankings (Fold 2)
- `assets/shap_fold3_ranking.csv` — Top-10 SHAP feature rankings (Fold 3)
- `assets/shap_global_importance.csv` — Aggregate SHAP feature importance
- `assets/paired_model_tests_exploratory.csv` — Paired statistical tests between models
- `assets/demographic_group_metrics_exploratory.csv` — Per-group performance metrics
- `assets/calibration_bins.csv` — Calibration bin data

All outputs are saved to the directory specified by `OUTPUT_DIR` in `config.py` (default: `./assets/`). SVG files are vector versions of the PNG figures and render clearly at any size in markdown previews.