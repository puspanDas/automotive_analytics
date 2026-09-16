import streamlit as st
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.advanced_engine.head_master import run_forecasting_pipeline
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand

st.set_page_config(page_title="Forecasting — AutoAnalytics Pro", page_icon="🔮", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("crystal_ball", t["accent_primary"])} Universal What-If Forecasting', unsafe_allow_html=True)
st.markdown("*Predict future outcomes by tweaking a modifier variable. Powered by the Advanced Engine.*")

if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload your main dataset first.")
    st.stop()

df = st.session_state.df

# Filter to numeric columns only
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

if len(numeric_cols) < 2:
    st.error("Forecasting requires at least 2 numeric columns in your dataset.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    target_col = st.selectbox("🎯 Target Variable (What to predict)", numeric_cols, index=0)
with col2:
    modifier_col = st.selectbox("🎛️ Modifier Variable (What to tweak)", numeric_cols, index=1 if len(numeric_cols)>1 else 0)

st.markdown("---")

adjustment_pct = st.slider(f"Adjust '{modifier_col}' by (%)", min_value=-100.0, max_value=200.0, value=10.0, step=1.0)

if st.button("🚀 Run Forecast", type="primary", use_container_width=True):
    with st.spinner("Head Master is coordinating the Vice Masters and Servants..."):
        try:
            results = run_forecasting_pipeline(df, target_col, modifier_col, adjustment_pct)
            
            # Display results
            st.plotly_chart(results['figure'], use_container_width=True)
            
            # Summary Metrics
            c1, c2, c3 = st.columns(3)
            c1.metric("Model R² Score", f"{results['r2_score']:.2f}", help="Closer to 1.0 means a stronger prediction.")
            c2.metric("Original Average Target", f"{results['mean_original']:,.2f}")
            c3.metric("Forecasted Average Target", f"{results['mean_forecast']:,.2f}", delta=f"{results['mean_forecast'] - results['mean_original']:,.2f}")
            
        except Exception as e:
            st.error(f"⚠️ Forecasting Failed: {str(e)}")
