import json
import os
import pandas as pd


def run_dataset_audit(train_df, test_df, target, output_dir):
    """Performs dataset quality and leakage checks, saving the summary to JSON."""
    audit = {
        'train_rows': int(len(train_df)),
        'test_rows': int(len(test_df)),
        'n_features_including_target': int(train_df.shape[1]),
        'train_missing_cells': int(train_df.isna().sum().sum()),
        'test_missing_cells': int(test_df.isna().sum().sum()),
        'train_duplicate_rows': int(train_df.duplicated().sum()),
        'test_duplicate_rows': int(test_df.duplicated().sum()),
        'train_target_distribution': train_df[target].value_counts(dropna=False).to_dict(),
        'test_target_distribution': test_df[target].value_counts(dropna=False).to_dict(),
        'train_test_exact_row_overlap': int(
            pd.util.hash_pandas_object(test_df, index=False)
            .isin(pd.util.hash_pandas_object(train_df, index=False))
            .sum()
        ),
    }

    print("Dataset Audit:\n", json.dumps(audit, indent=2, default=str))

    audit_path = os.path.join(output_dir, 'dataset_audit.json')
    with open(audit_path, 'w') as f:
        json.dump(audit, f, indent=2, default=str)

    summary_df = pd.DataFrame({
        'dtype': train_df.dtypes.astype(str),
        'train_missing': train_df.isna().sum(),
        'test_missing': test_df.isna().sum(),
        'unique_train': train_df.nunique(dropna=False),
    })
    summary_df.to_csv(os.path.join(output_dir, 'feature_audit.csv'))

    if train_df[target].nunique() != 2:
        raise ValueError("This pipeline expects binary classification. Confirm target coding.")
    if train_df[target].isna().any() or test_df[target].isna().any():
        raise ValueError("Target contains missing values; clean/resolve them before analysis.")

    return audit
