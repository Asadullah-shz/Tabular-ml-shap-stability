import glob
import os
import zipfile
import pandas as pd


def load_data(config):
    """Loads train and test datasets from either direct CSVs or a ZIP archive."""
    if config.USE_DIRECT_CSV:
        train_path, test_path = config.TRAIN_CSV, config.TEST_CSV
    else:
        if not os.path.exists(config.PROJECT_ZIP):
            raise FileNotFoundError(
                f"Project ZIP not found: {config.PROJECT_ZIP}\n"
                "Update PROJECT_ZIP in config.py, or set USE_DIRECT_CSV=True and provide CSV paths."
            )
        with zipfile.ZipFile(config.PROJECT_ZIP) as z:
            z.extractall(config.EXTRACT_DIR)

        train_candidates = glob.glob(
            os.path.join(config.EXTRACT_DIR, '**/adult_train_clean.csv'), recursive=True
        )
        test_candidates = glob.glob(
            os.path.join(config.EXTRACT_DIR, '**/adult_test_clean.csv'), recursive=True
        )

        if not train_candidates:
            raise FileNotFoundError("Could not find adult_train_clean.csv inside ZIP.")
        if not test_candidates:
            raise FileNotFoundError("Could not find adult_test_clean.csv inside ZIP.")

        train_path, test_path = train_candidates[0], test_candidates[0]

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    assert config.TARGET in train_df.columns and config.TARGET in test_df.columns, (
        f"Target column {config.TARGET!r} not found."
    )
    assert set(train_df.columns) == set(test_df.columns), "Train/test columns differ."

    print(f"Loaded Train: {train_df.shape} | Test: {test_df.shape}")
    return train_df, test_df
