import warnings
import config
from src.audit import run_dataset_audit
from src.data_loader import load_data
from src.evaluation import evaluate_holdout, run_cross_validation
from src.modeling import build_pipelines
from src.visualization import plot_cv_comparison, plot_holdout_curves

warnings.filterwarnings('ignore')


def main():
    # 1. Load Data
    train_df, test_df = load_data(config)

    # 2. Audit Dataset
    run_dataset_audit(train_df, test_df, config.TARGET, config.OUTPUT_DIR)

    # 3. Split Features & Target
    X_train = train_df.drop(columns=[config.TARGET]).copy()
    y_train = train_df[config.TARGET].astype(int).copy()
    X_test = test_df.drop(columns=[config.TARGET]).copy()
    y_test = test_df[config.TARGET].astype(int).copy()

    # 4. Build Pipelines
    pipelines = build_pipelines(X_train, seed=config.SEED)

    # 5. Cross-Validation (Training Data Only)
    cv_results, _ = run_cross_validation(
        pipelines, X_train, y_train,
        cv_splits=config.CV_SPLITS,
        cv_repeats=config.CV_REPEATS,
        seed=config.SEED,
        output_dir=config.OUTPUT_DIR,
    )

    # 6. Select Best Model & Evaluate on Hold-out Test Set
    best_name = cv_results.iloc[0]['model']
    print(f"\nSelected best model by CV ROC-AUC: {best_name}")
    _, test_prob, _, _ = evaluate_holdout(
        best_name, pipelines[best_name], X_train, y_train, X_test, y_test, config.OUTPUT_DIR
    )

    # 7. Generate Figures
    plot_cv_comparison(cv_results, config.OUTPUT_DIR)
    plot_holdout_curves(y_test, test_prob, best_name, config.OUTPUT_DIR)
    print(f"\nAll outputs saved to: {config.OUTPUT_DIR}")


if __name__ == '__main__':
    main()
