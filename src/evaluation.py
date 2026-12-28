import json
import os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate


def run_cross_validation(pipelines, X_train, y_train, cv_splits, cv_repeats, seed, output_dir):
    """Runs repeated stratified K-fold CV on training data only."""
    cv = RepeatedStratifiedKFold(n_splits=cv_splits, n_repeats=cv_repeats, random_state=seed)
    scoring = {
        'roc_auc': 'roc_auc',
        'average_precision': 'average_precision',
        'f1': 'f1',
        'balanced_accuracy': 'balanced_accuracy',
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
    }

    cv_rows, cv_raw = [], {}
    for name, pipe in pipelines.items():
        print(f"Cross-validating: {name}")
        res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=1, return_train_score=False, error_score='raise'
        )
        cv_raw[name] = res
        row = {'model': name}
        for metric in scoring:
            vals = res['test_' + metric]
            mean, std = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ci_margin = 1.96 * std / np.sqrt(len(vals))
            row[f'{metric}_mean'] = mean
            row[f'{metric}_std'] = std
            row[f'{metric}_95ci_low'] = float(mean - ci_margin)
            row[f'{metric}_95ci_high'] = float(mean + ci_margin)
        row['fit_time_mean_s'] = float(np.mean(res['fit_time']))
        cv_rows.append(row)

    cv_results = pd.DataFrame(cv_rows).sort_values('roc_auc_mean', ascending=False)
    cv_results.to_csv(os.path.join(output_dir, 'cross_validation_summary.csv'), index=False)

    fold_rows = []
    for name, res in cv_raw.items():
        for j in range(len(res['test_roc_auc'])):
            fold_rows.append({
                'model': name,
                'repeat_fold': j,
                **{m: float(res['test_' + m][j]) for m in scoring},
            })
    pd.DataFrame(fold_rows).to_csv(
        os.path.join(output_dir, 'cross_validation_fold_scores.csv'), index=False
    )

    return cv_results, cv_raw


def evaluate_holdout(best_name, best_pipe_template, X_train, y_train, X_test, y_test, output_dir):
    """Fits the selected CV model on full training data and evaluates once on the untouched test set."""
    best_pipeline = clone(best_pipe_template)
    best_pipeline.fit(X_train, y_train)

    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)

    final_metrics = {
        'selected_model_by_training_CV_ROC_AUC': best_name,
        'test_accuracy': accuracy_score(y_test, test_pred),
        'test_roc_auc': roc_auc_score(y_test, test_prob),
        'test_pr_auc': average_precision_score(y_test, test_prob),
        'test_f1': f1_score(y_test, test_pred, zero_division=0),
        'test_precision': precision_score(y_test, test_pred, zero_division=0),
        'test_recall': recall_score(y_test, test_pred, zero_division=0),
        'test_balanced_accuracy': balanced_accuracy_score(y_test, test_pred),
        'test_brier': brier_score_loss(y_test, test_prob),
        'test_log_loss': log_loss(y_test, test_prob),
        'threshold': 0.5,
    }

    print("\nFinal Hold-out Metrics:\n", json.dumps(final_metrics, indent=2))
    print("\n", classification_report(y_test, test_pred, digits=4, zero_division=0))

    pd.DataFrame([final_metrics]).to_csv(
        os.path.join(output_dir, 'final_holdout_metrics.csv'), index=False
    )
    with open(os.path.join(output_dir, 'final_holdout_metrics.json'), 'w') as f:
        json.dump(final_metrics, f, indent=2)

    return best_pipeline, test_prob, test_pred, final_metrics
