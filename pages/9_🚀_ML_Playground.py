"""
🚀 ML Playground — Interactive AutoML & Real-Time Prediction Sandbox
Train, evaluate, and predict with any dataset — zero coding required.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.advanced_engine.head_master import run_ml_pipeline
from utils.theme_manager import (
    apply_theme, get_current_theme, icon, icon_badge, render_sidebar_brand
)
from utils.session_manager import track_change

st.set_page_config(
    page_title="ML Playground — AutoAnalytics Pro",
    page_icon="🚀",
    layout="wide",
)

apply_theme()
t = get_current_theme()

# ── Sidebar ──
with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

# ══════════════════════════════════════════════════════
# PAGE HEADER
# ══════════════════════════════════════════════════════

st.markdown(f"""
<div style="background: linear-gradient(135deg, {t['accent_primary_glow']}, {t['accent_secondary_glow']});
            backdrop-filter: blur(20px); border: 1px solid {t['border_subtle']};
            border-radius: 20px; padding: 2.5rem 2rem; margin-bottom: 2rem;
            position: relative; overflow: hidden; text-align: center;
            box-shadow: 0 20px 40px rgba(0,0,0,0.3);">
    <div style="position:relative; z-index:1;">
        <div style="margin-bottom: 0.8rem;">{icon("rocket", t['accent_primary'], 42)}</div>
        <div style="font-family: 'Outfit', sans-serif; font-size: 2.4rem; font-weight: 800;
                    background: linear-gradient(135deg, {t['text_primary']}, {t['text_secondary']});
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                    margin-bottom: 0.6rem;">ML Playground</div>
        <div style="font-size: 1.05rem; color: {t['text_secondary']}; max-width: 600px; margin: 0 auto;">
            Train machine learning models on any dataset. Evaluate performance visually.
            Make real-time predictions with an interactive sandbox.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Data check ──
if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df

# ══════════════════════════════════════════════════════
# SECTION 1 — MODEL CONFIGURATION
# ══════════════════════════════════════════════════════

st.markdown(f'### {icon("settings", t["accent_primary"])} Model Configuration', unsafe_allow_html=True)

all_cols = df.columns.tolist()
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

# ── Target Selection ──
col_target, col_algo = st.columns([1, 1])

with col_target:
    target_col = st.selectbox(
        "🎯 Target Variable (What to predict)",
        all_cols,
        index=0,
        help="Choose the column you want the model to predict.",
        key="ml_target",
    )

# Auto-detect problem type
is_target_numeric = pd.api.types.is_numeric_dtype(df[target_col])
n_unique = df[target_col].nunique()
if not is_target_numeric:
    auto_problem = 'classification'
elif n_unique <= 20 and n_unique / max(len(df), 1) < 0.05:
    auto_problem = 'classification'
else:
    auto_problem = 'regression'

with col_algo:
    algorithm = st.selectbox(
        "🤖 Algorithm",
        ['Random Forest', 'Gradient Boosting', 'Linear / Logistic'],
        index=0,
        help="Random Forest and Gradient Boosting are powerful for complex patterns. Linear/Logistic is simpler and more interpretable.",
        key="ml_algorithm",
    )

# ── Problem type badge ──
prob_icon = icon("trend_up", t['accent_success'], 16) if auto_problem == 'regression' else icon("tag", t['accent_purple'], 16)
prob_label = "Regression" if auto_problem == 'regression' else "Classification"
prob_color = t['accent_success'] if auto_problem == 'regression' else t['accent_purple']
st.markdown(f"""
<div style="display:inline-flex; align-items:center; gap:0.5rem;
            background:{t['bg_glass']}; border:1px solid {prob_color};
            border-radius:8px; padding:0.4rem 1rem; font-size:0.85rem;
            color:{prob_color}; font-weight:600; margin-bottom:1rem;">
    {prob_icon} Auto-Detected: <strong>{prob_label}</strong>
    &nbsp;•&nbsp; {n_unique} unique values in target
</div>
""", unsafe_allow_html=True)

# ── Feature Selection ──
available_features = [c for c in all_cols if c != target_col]

# Default: pick up to 8 features, prioritizing numeric ones
default_features = [c for c in numeric_cols if c != target_col][:6]
remaining_cat = [c for c in categorical_cols if c != target_col][:2]
default_features += remaining_cat
if not default_features:
    default_features = available_features[:5]

feature_cols = st.multiselect(
    "📊 Predictor Features (choose columns that influence the target)",
    available_features,
    default=default_features,
    help="Select the columns the model should use for prediction. Both numeric and categorical columns are supported.",
    key="ml_features",
)

# ── Hyperparameters ──
col_split, col_est, col_depth = st.columns(3)

with col_split:
    test_size = st.slider("Test Split (%)", 10, 50, 20, 5, key="ml_test_split",
                          help="Percentage of data held out for testing.") / 100

with col_est:
    n_estimators = st.slider("Trees / Iterations", 50, 500, 100, 50, key="ml_estimators",
                             help="Number of trees (Random Forest) or boosting iterations (Gradient Boosting).")

with col_depth:
    max_depth_val = st.slider("Max Depth", 0, 30, 0, 1, key="ml_depth",
                              help="Maximum tree depth. 0 = no limit (auto).")
    max_depth = max_depth_val if max_depth_val > 0 else None

st.markdown("---")

# ══════════════════════════════════════════════════════
# SECTION 2 — TRAIN & EVALUATE
# ══════════════════════════════════════════════════════

if len(feature_cols) < 1:
    st.info("👆 Select at least **1 predictor feature** to enable training.")
    st.stop()

train_btn = st.button("🚀 Train Model & Evaluate", type="primary", use_container_width=True, key="ml_train_btn")

if train_btn:
    with st.spinner("Training model and computing evaluation metrics..."):
        try:
            results = run_ml_pipeline(
                df, target_col, feature_cols, algorithm,
                problem_type=auto_problem,
                test_size=test_size,
                hyperparams={'n_estimators': n_estimators, 'max_depth': max_depth},
            )
            st.session_state.ml_results = results
            track_change()
        except Exception as e:
            st.error(f"⚠️ Training Failed: {str(e)}")
            st.session_state.ml_results = None

# ── Display Results ──
if st.session_state.get('ml_results'):
    results = st.session_state.ml_results
    metrics = results['metrics']
    problem_type = results['problem_type']

    # ── Metric Cards ──
    st.markdown(f'### {icon("chart_bar", t["accent_primary"])} Model Performance', unsafe_allow_html=True)

    st.markdown(f"""
    <div style="display:inline-flex; align-items:center; gap:0.5rem;
                background:{t['bg_glass']}; border:1px solid {t['border_subtle']};
                border-radius:8px; padding:0.35rem 0.9rem; font-size:0.78rem;
                color:{t['text_secondary']}; margin-bottom:1rem;">
        {icon("brain", t['accent_secondary'], 14)}
        <strong>{results['algorithm']}</strong> &nbsp;•&nbsp;
        Train: {results['train_size']:,} rows &nbsp;•&nbsp;
        Test: {results['test_count']:,} rows &nbsp;•&nbsp;
        Features: {len(results['feature_names'])}
    </div>
    """, unsafe_allow_html=True)

    if problem_type == 'regression':
        c1, c2, c3 = st.columns(3)
        r2_val = metrics['r2']
        r2_color = t['accent_success'] if r2_val >= 0.7 else t['accent_primary'] if r2_val >= 0.4 else t['accent_danger']
        c1.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{r2_color};">{r2_val:.4f}</div>
            <div class="metric-label">R² Score</div>
        </div>
        """, unsafe_allow_html=True)
        c2.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['mae']:,.2f}</div>
            <div class="metric-label">Mean Abs Error</div>
        </div>
        """, unsafe_allow_html=True)
        c3.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['rmse']:,.2f}</div>
            <div class="metric-label">RMSE</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        c1, c2, c3, c4 = st.columns(4)
        acc_color = t['accent_success'] if metrics['accuracy'] >= 0.7 else t['accent_primary'] if metrics['accuracy'] >= 0.5 else t['accent_danger']
        c1.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{acc_color};">{metrics['accuracy']:.1%}</div>
            <div class="metric-label">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
        c2.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['precision']:.1%}</div>
            <div class="metric-label">Precision</div>
        </div>
        """, unsafe_allow_html=True)
        c3.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['recall']:.1%}</div>
            <div class="metric-label">Recall</div>
        </div>
        """, unsafe_allow_html=True)
        c4.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['f1']:.1%}</div>
            <div class="metric-label">F1 Score</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Evaluation Charts ──
    st.markdown(f'### {icon("chart_line", t["accent_primary"])} Visual Evaluation', unsafe_allow_html=True)

    figures = results['figures']

    if problem_type == 'regression':
        tab_perf, tab_imp = st.tabs(["📈 Predictions & Residuals", "🏆 Feature Importance"])

        with tab_perf:
            col_c1, col_c2 = st.columns(2)
            if figures.get('actual_vs_predicted'):
                with col_c1:
                    st.plotly_chart(figures['actual_vs_predicted'], use_container_width=True, key="ml_avp")
            if figures.get('residuals'):
                with col_c2:
                    st.plotly_chart(figures['residuals'], use_container_width=True, key="ml_res")

        with tab_imp:
            if figures.get('feature_importance'):
                st.plotly_chart(figures['feature_importance'], use_container_width=True, key="ml_fi")
            else:
                st.info("Feature importance is not available for this model type.")

    else:
        tabs = ["📊 Confusion Matrix", "🏆 Feature Importance"]
        if figures.get('roc_curve'):
            tabs.append("📈 ROC Curve")

        tab_objs = st.tabs(tabs)

        with tab_objs[0]:
            if figures.get('confusion_matrix'):
                st.plotly_chart(figures['confusion_matrix'], use_container_width=True, key="ml_cm")

        with tab_objs[1]:
            if figures.get('feature_importance'):
                st.plotly_chart(figures['feature_importance'], use_container_width=True, key="ml_fi_cls")
            else:
                st.info("Feature importance is not available for this model type.")

        if len(tab_objs) > 2:
            with tab_objs[2]:
                st.plotly_chart(figures['roc_curve'], use_container_width=True, key="ml_roc")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # SECTION 3 — PREDICTION SANDBOX
    # ══════════════════════════════════════════════════════

    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:1rem;">
        <div>{icon("lightning", t['accent_primary'], 28)}</div>
        <div>
            <div style="font-family:'Outfit',sans-serif; font-size:1.4rem; font-weight:700;
                        color:{t['text_primary']};">Real-Time Prediction Sandbox</div>
            <div style="font-size:0.85rem; color:{t['text_secondary']};">
                Adjust the inputs below and watch the model predict live.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    @st.fragment
    def render_sandbox():
        model = results['model']
        feature_names = results['feature_names']
        feature_col_list = results['feature_cols']
        cat_maps = results['category_mappings']
        prob_type = results['problem_type']
        cls_names = results['class_names']

        input_values = []

        # Create input widgets — 3 columns of inputs
        n_features = len(feature_col_list)
        cols_per_row = 3
        rows = (n_features + cols_per_row - 1) // cols_per_row

        for row_idx in range(rows):
            ui_cols = st.columns(cols_per_row)
            for col_idx in range(cols_per_row):
                feat_idx = row_idx * cols_per_row + col_idx
                if feat_idx >= n_features:
                    break

                col_name = feature_col_list[feat_idx]
                with ui_cols[col_idx]:
                    if col_name in cat_maps:
                        # Categorical — selectbox
                        categories = cat_maps[col_name]
                        selected = st.selectbox(
                            f"🏷️ {col_name}",
                            categories,
                            key=f"sandbox_{col_name}",
                        )
                        input_values.append(float(categories.index(selected)))
                    else:
                        # Numeric — slider
                        col_data = df[col_name].dropna()
                        if len(col_data) == 0:
                            input_values.append(0.0)
                            continue
                        col_min = float(col_data.min())
                        col_max = float(col_data.max())
                        col_mean = float(col_data.mean())

                        # Handle edge case where min == max
                        if col_min == col_max:
                            col_max = col_min + 1.0

                        # Determine step
                        col_range = col_max - col_min
                        step = col_range / 100.0 if col_range > 0 else 0.1

                        val = st.slider(
                            f"📊 {col_name}",
                            min_value=col_min,
                            max_value=col_max,
                            value=float(np.clip(col_mean, col_min, col_max)),
                            step=step,
                            key=f"sandbox_{col_name}",
                        )
                        input_values.append(float(val))

        # Run prediction
        input_arr = np.array(input_values).reshape(1, -1)
        prediction = model.predict(input_arr)[0]

        # Display prediction in a glassmorphic card
        if prob_type == 'regression':
            pred_display = f"{prediction:,.2f}"
            pred_subtitle = f"Predicted {target_col}"
        else:
            if cls_names and 0 <= int(prediction) < len(cls_names):
                pred_display = str(cls_names[int(prediction)])
            else:
                pred_display = str(prediction)
            pred_subtitle = f"Predicted Class for {target_col}"

            # Show confidence if available
            if hasattr(model, 'predict_proba'):
                try:
                    proba = model.predict_proba(input_arr)[0]
                    confidence = proba.max() * 100
                    pred_subtitle += f" &nbsp;•&nbsp; Confidence: {confidence:.1f}%"
                except Exception:
                    pass

        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {t['bg_glass']}, {t['accent_primary_glow']});
                    backdrop-filter: blur(24px); border: 1px solid {t['accent_primary']};
                    border-radius: 20px; padding: 2rem; text-align: center;
                    margin-top: 1.5rem; box-shadow: 0 12px 40px rgba(0,0,0,0.4),
                    0 0 60px {t['accent_primary_glow']};">
            <div style="font-size: 0.8rem; color: {t['text_secondary']}; text-transform: uppercase;
                        letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                {icon("lightning", t['accent_primary'], 18)} Model Prediction
            </div>
            <div style="font-family: 'Outfit', sans-serif; font-size: 2.8rem; font-weight: 800;
                        color: {t['accent_primary']}; line-height: 1.2; margin-bottom: 0.4rem;">
                {pred_display}
            </div>
            <div style="font-size: 0.85rem; color: {t['text_secondary']};">
                {pred_subtitle}
            </div>
        </div>
        """, unsafe_allow_html=True)

    render_sandbox()

# ── Footer ──
st.markdown("---")
st.markdown(f"""
<div style="text-align: center; color: {t['text_muted']}; font-size: 0.75rem; padding: 1rem 0;">
    ML Playground • AutoAnalytics Pro v1.2 • Powered by scikit-learn &amp; Plotly
</div>
""", unsafe_allow_html=True)
