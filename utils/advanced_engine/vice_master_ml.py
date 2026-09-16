"""
vice_master_ml.py — Vice Master: ML Playground Pipeline Coordinator
Handles preprocessing, train/test split, model training, and evaluation orchestration.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .servant_model_trainer import train_generic_model
from .servant_evaluator import (
    compute_regression_metrics, compute_classification_metrics,
    plot_feature_importance, plot_actual_vs_predicted, plot_residuals,
    plot_confusion_matrix, plot_roc_curve,
)


# ══════════════════════════════════════════════════════
# Data Preprocessing
# ══════════════════════════════════════════════════════

def _preprocess_features(df, feature_cols, target_col):
    """
    Prepare features for scikit-learn:
      - Drop rows where the target is NaN.
      - Fill numeric NaN with column median.
      - Encode categoricals via pd.factorize and store mappings.
      - Return X (ndarray), y (ndarray), feature_names (list), category_mappings (dict).

    category_mappings: {col_name: list_of_categories} for inverse lookup in the sandbox.
    """
    work = df[feature_cols + [target_col]].copy()

    # Drop rows with missing target
    work = work.dropna(subset=[target_col])

    category_mappings = {}
    feature_names = []

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(work[col]):
            # Fill numeric NaN with median
            median_val = work[col].median()
            work[col] = work[col].fillna(median_val if pd.notna(median_val) else 0)
            feature_names.append(col)
        else:
            # Categorical — factorize
            codes, uniques = pd.factorize(work[col].fillna('_Missing_'))
            work[col] = codes
            category_mappings[col] = list(uniques)
            feature_names.append(col)

    X = work[feature_cols].values.astype(np.float64)
    y_raw = work[target_col]

    return X, y_raw, feature_names, category_mappings


def _detect_problem_type(series):
    """
    Heuristic to determine if the target is regression or classification.
    Returns 'classification' or 'regression'.
    """
    if not pd.api.types.is_numeric_dtype(series):
        return 'classification'

    n_unique = series.nunique()
    # If very few unique values relative to count, treat as classification
    if n_unique <= 20 and n_unique / len(series) < 0.05:
        return 'classification'

    return 'regression'


# ══════════════════════════════════════════════════════
# Full ML Pipeline
# ══════════════════════════════════════════════════════

def run_ml(df, target_col, feature_cols, algorithm, problem_type_override=None,
           test_size=0.2, hyperparams=None):
    """
    End-to-end ML pipeline:
      1. Preprocess features (encoding, imputation).
      2. Split into train/test.
      3. Train the selected model.
      4. Compute metrics.
      5. Generate evaluation charts.

    Args:
        df: Full DataFrame.
        target_col: Name of target column.
        feature_cols: List of predictor column names.
        algorithm: 'Random Forest', 'Gradient Boosting', or 'Linear / Logistic'.
        problem_type_override: Force 'regression' or 'classification', or None for auto-detect.
        test_size: Fraction of data for testing (0..1).
        hyperparams: Dict with optional 'n_estimators', 'max_depth'.

    Returns:
        dict with keys:
            model, problem_type, metrics, figures, feature_names,
            category_mappings, class_names, X_test, y_test, y_pred
    """
    if hyperparams is None:
        hyperparams = {}

    # 1. Preprocess
    X, y_raw, feature_names, category_mappings = _preprocess_features(
        df, feature_cols, target_col
    )

    # 2. Detect or use overridden problem type
    problem_type = problem_type_override or _detect_problem_type(y_raw)

    # Encode target for classification
    class_names = None
    if problem_type == 'classification':
        codes, uniques = pd.factorize(y_raw)
        y = codes
        class_names = list(uniques)
    else:
        y = y_raw.values.astype(np.float64)

    # 3. Train/test split
    if len(X) < 10:
        raise ValueError("Dataset too small for ML training. Need at least 10 rows.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # 4. Train
    model = train_generic_model(X_train, y_train, algorithm, problem_type, **hyperparams)

    # 5. Predict
    y_pred = model.predict(X_test)

    # 6. Metrics
    if problem_type == 'regression':
        metrics = compute_regression_metrics(y_test, y_pred)
    else:
        metrics = compute_classification_metrics(y_test, y_pred)

    # 7. Figures
    figures = {}
    figures['feature_importance'] = plot_feature_importance(model, feature_names, problem_type)

    if problem_type == 'regression':
        figures['actual_vs_predicted'] = plot_actual_vs_predicted(y_test, y_pred)
        figures['residuals'] = plot_residuals(y_test, y_pred)
    else:
        display_names = class_names if class_names else None
        figures['confusion_matrix'] = plot_confusion_matrix(y_test, y_pred, display_names)

        # ROC curve (binary only)
        if hasattr(model, 'predict_proba'):
            try:
                y_pred_proba = model.predict_proba(X_test)
                roc_fig = plot_roc_curve(y_test, y_pred_proba, display_names)
                if roc_fig:
                    figures['roc_curve'] = roc_fig
            except Exception:
                pass

    return {
        'model': model,
        'problem_type': problem_type,
        'algorithm': algorithm,
        'metrics': metrics,
        'figures': figures,
        'feature_names': feature_names,
        'feature_cols': feature_cols,
        'category_mappings': category_mappings,
        'class_names': class_names,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'test_size': test_size,
        'train_size': len(X_train),
        'test_count': len(X_test),
    }
