import os

# Data paths
USE_DIRECT_CSV = False
PROJECT_ZIP = '/content/drive/MyDrive/Machine Learning for Tabular Classification/01_explainable_ml_tabular.zip'
EXTRACT_DIR = './research_project'
TRAIN_CSV = './data/adult_train_clean.csv'
TEST_CSV = './data/adult_test_clean.csv'

# Output directory
OUTPUT_DIR = './research_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Experiment configuration
TARGET = 'target'
SEED = 42
CV_SPLITS = 5
CV_REPEATS = 2  # Increase to 3+ for stronger estimates

# SHAP configuration (for downstream explainability scripts)
SHAP_BACKGROUND_N = 60
SHAP_EXPLAIN_N = 100
SHAP_NSAMPLES = 100
