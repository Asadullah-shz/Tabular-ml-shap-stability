import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def build_pipelines(X_train, seed=42):
    """Creates preprocessing and classifier pipelines using training column types only."""
    numeric_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])
    preprocessor = ColumnTransformer([
        ('num', numeric_pipe, numeric_cols),
        ('cat', categorical_pipe, categorical_cols),
    ])

    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=2000, class_weight='balanced', random_state=seed
        ),
        'Decision Tree': DecisionTreeClassifier(
            class_weight='balanced', random_state=seed, min_samples_leaf=5
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, class_weight='balanced_subsample', random_state=seed, n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric='logloss',
            random_state=seed, n_jobs=-1
        ),
        'MLP Neural Network': MLPClassifier(
            hidden_layer_sizes=(100, 50), max_iter=300,
            early_stopping=True, random_state=seed
        ),
    }

    pipelines = {
        name: Pipeline([('preprocess', clone(preprocessor)), ('model', clone(model))])
        for name, model in models.items()
    }

    print(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")
    print(f"Models: {list(pipelines.keys())}")
    return pipelines
