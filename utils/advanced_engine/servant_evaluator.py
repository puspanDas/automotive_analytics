"""
servant_evaluator.py — ML Evaluation Metrics & Plotly Visualizers
Computes classification/regression metrics and generates evaluation charts.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_absolute_error, mean_squared_error,
    confusion_matrix, roc_curve, auc,
)

import sys, os

# Import chart theming helpers
try:
    from utils.chart_builder import _apply_theme, _get_theme_colors, _build_chart_colors
except ImportError:
    root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if root_path not in sys.path:
        sys.path.insert(0, root_path)
    try:
        from utils.chart_builder import _apply_theme, _get_theme_colors, _build_chart_colors
    except ImportError:
        def _apply_theme(fig, height=450): return fig
        def _get_theme_colors():
            return {'primary': '#F59E0B', 'secondary': '#3B82F6', 'success': '#10B981',
                    'danger': '#EF4444', 'purple': '#8B5CF6', 'text': '#E2E8F0',
                    'text_secondary': '#94A3B8', 'bg_primary': '#0B0D14',
                    'bg_secondary': '#121520', 'primary_glow': 'rgba(245, 158, 11, 0.35)'}
        def _build_chart_colors():
            return ['#F59E0B', '#3B82F6', '#10B981', '#EF4444', '#8B5CF6',
                    '#EC4899', '#06B6D4', '#F97316', '#6366F1', '#14B8A6']


# ══════════════════════════════════════════════════════
# Metric Computation
# ══════════════════════════════════════════════════════

def compute_regression_metrics(y_true, y_pred):
    """Compute R², MAE, and RMSE for regression."""
    return {
        'r2': r2_score(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def compute_classification_metrics(y_true, y_pred):
    """Compute accuracy, precision, recall, and F1 for classification."""
    avg = 'weighted' if len(set(y_true)) > 2 else 'binary'
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=avg, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=avg, zero_division=0),
        'f1': f1_score(y_true, y_pred, average=avg, zero_division=0),
    }


# ══════════════════════════════════════════════════════
# Feature Importance Chart
# ══════════════════════════════════════════════════════

def plot_feature_importance(model, feature_names, problem_type):
    """
    Generate a horizontal bar chart of feature importances.
    Works with tree-based models (feature_importances_) and linear models (coef_).
    """
    tc = _get_theme_colors()

    # Extract importances
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        if coef.ndim > 1:
            importances = np.mean(np.abs(coef), axis=0)
        else:
            importances = np.abs(coef)
    else:
        return None

    # Sort descending
    sorted_idx = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_vals = importances[sorted_idx]

    fig = go.Figure(go.Bar(
        y=sorted_names[:15],
        x=sorted_vals[:15],
        orientation='h',
        marker=dict(
            color=sorted_vals[:15],
            colorscale=[[0, tc['secondary']], [1, tc['primary']]],
            line=dict(width=0),
        ),
    ))
    fig.update_layout(
        title='Feature Importance',
        xaxis_title='Importance',
        yaxis=dict(autorange='reversed'),
    )
    return _apply_theme(fig, height=max(300, len(sorted_names[:15]) * 32))


# ══════════════════════════════════════════════════════
# Regression Visualizers
# ══════════════════════════════════════════════════════

def plot_actual_vs_predicted(y_true, y_pred):
    """Scatter plot of actual vs predicted values with perfect-prediction line."""
    tc = _get_theme_colors()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred,
        mode='markers',
        name='Predictions',
        marker=dict(color=tc['secondary'], opacity=0.55, size=6),
    ))
    # Perfect prediction line
    all_vals = np.concatenate([y_true, y_pred])
    mn, mx = all_vals.min(), all_vals.max()
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color=tc['primary'], width=2, dash='dash'),
    ))
    fig.update_layout(
        title='Actual vs Predicted',
        xaxis_title='Actual',
        yaxis_title='Predicted',
    )
    return _apply_theme(fig)


def plot_residuals(y_true, y_pred):
    """Histogram of residuals (errors)."""
    tc = _get_theme_colors()
    residuals = y_true - y_pred

    fig = go.Figure(go.Histogram(
        x=residuals,
        nbinsx=30,
        marker_color=tc['purple'],
        opacity=0.8,
        name='Residuals',
    ))
    fig.update_layout(
        title='Residuals Distribution',
        xaxis_title='Residual (Actual − Predicted)',
        yaxis_title='Count',
    )
    return _apply_theme(fig, height=350)


# ══════════════════════════════════════════════════════
# Classification Visualizers
# ══════════════════════════════════════════════════════

def plot_confusion_matrix(y_true, y_pred, class_names=None):
    """Interactive Plotly heatmap confusion matrix."""
    tc = _get_theme_colors()
    cm = confusion_matrix(y_true, y_pred)

    if class_names is None:
        class_names = [str(c) for c in sorted(set(y_true))]

    # Truncate labels for readability
    labels = [str(n)[:18] for n in class_names]

    fig = px.imshow(
        cm,
        x=labels, y=labels,
        color_continuous_scale=[[0, tc['bg_secondary']], [0.5, tc['secondary']], [1, tc['primary']]],
        text_auto=True,
        aspect='auto',
        title='Confusion Matrix',
    )
    fig.update_layout(
        xaxis_title='Predicted',
        yaxis_title='Actual',
    )
    return _apply_theme(fig, height=max(350, len(labels) * 40))


def plot_roc_curve(y_true, y_pred_proba, class_names=None):
    """
    Plot ROC curve. Supports binary classification only (returns None for multi-class).
    """
    tc = _get_theme_colors()
    unique_classes = sorted(set(y_true))
    if len(unique_classes) != 2:
        return None  # ROC only for binary

    # y_pred_proba should be probabilities for the positive class
    if y_pred_proba.ndim > 1:
        proba = y_pred_proba[:, 1]
    else:
        proba = y_pred_proba

    fpr, tpr, _ = roc_curve(y_true, proba, pos_label=unique_classes[1])
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC (AUC = {roc_auc:.3f})',
        line=dict(color=tc['primary'], width=3),
        fill='tozeroy',
        fillcolor=tc['primary_glow'],
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Baseline',
        line=dict(color=tc['text_secondary'], width=1, dash='dash'),
    ))
    fig.update_layout(
        title=f'ROC Curve (AUC = {roc_auc:.3f})',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
    )
    return _apply_theme(fig)
