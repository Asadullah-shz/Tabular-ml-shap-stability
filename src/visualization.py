import os
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_cv_comparison(cv_results, output_dir):
    """Saves a horizontal bar chart comparing model CV ROC-AUC with 95% CIs."""
    df = cv_results.sort_values('roc_auc_mean', ascending=True)
    yerr = (df['roc_auc_95ci_high'] - df['roc_auc_95ci_low']) / 2

    plt.figure(figsize=(9, 5))
    plt.barh(df['model'], df['roc_auc_mean'], xerr=yerr, capsize=4)
    plt.xlabel('CV ROC-AUC (mean ± 95% CI)')
    plt.title('Model Comparison via Repeated Stratified Cross-Validation')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_cv_roc_auc_comparison.png'), dpi=300)
    plt.savefig(os.path.join(output_dir, 'fig_cv_roc_auc_comparison.svg'))
    plt.close()


def plot_holdout_curves(y_test, test_prob, model_name, output_dir):
    """Saves ROC and Precision-Recall curves for the selected hold-out model (PNG + SVG)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_test, test_prob, ax=axes[0], name=model_name)
    axes[0].set_title(f'ROC Curve ({model_name})')

    PrecisionRecallDisplay.from_predictions(y_test, test_prob, ax=axes[1], name=model_name)
    axes[1].set_title(f'Precision-Recall Curve ({model_name})')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_holdout_roc_pr_curves.png'), dpi=300)
    plt.savefig(os.path.join(output_dir, 'fig_holdout_roc_pr_curves.svg'))
    plt.close()
