"""
💬 Insight Chat — Zero-LLM Algorithmic Conversational Insights Explorer
0 GB VRAM • < 50 ms DuckDB + TF-IDF + Decision-Tree Rules + ANOVA Effect-Size Ranking.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from utils.ask_data_copilot import render_copilot_tab
from utils.duckdb_engine import compute_df_hash, register_table
from utils.insight_chat_engine import (
    _build_dataset_index,
    _mine_decision_tree_drivers,
    _mine_standout_effects,
)
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand

st.set_page_config(page_title="Insight Chat — AutoAnalytics Pro", page_icon="💬", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")
    st.markdown(f'##### {icon("lightning", "#10B981", 16)} Zero-LLM Engine', unsafe_allow_html=True)
    st.caption("Uses TF-IDF intent routing, DuckDB Parquet queries, Decision-Tree rules, and SciPy ANOVA. 0 GB GPU VRAM & 0 API keys required.")

st.markdown(f'# {icon("chat", t["accent_primary"])} Insight Chat & Auto-Discovery', unsafe_allow_html=True)
st.markdown("*Ask questions in plain English or click suggested insights — powered by DuckDB, Decision Trees, and statistical effect-size mining.*")

if st.session_state.get("df") is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df
if not st.session_state.get("parquet_path") or not st.session_state.get("dataset_hash"):
    _pq, _dh = register_table(
        df,
        table_name="dataset",
        dataset_name=st.session_state.get("dataset_name") or "dataset",
    )
    st.session_state.parquet_path = _pq
    st.session_state.dataset_hash = _dh

parquet_path = st.session_state.get("parquet_path")
dataset_hash = st.session_state.get("dataset_hash") or compute_df_hash(df)

tab_chat, tab_discover = st.tabs([
    "💬 Ask in Chat",
    "🔎 Auto-Mined Insights & Driver Rules",
])

with tab_chat:
    render_copilot_tab(
        df,
        parquet_path=parquet_path,
        dataset_name=st.session_state.get("dataset_name") or "dataset",
        key_prefix="insight_page",
    )

with tab_discover:
    @st.fragment
    def render_auto_discovery() -> None:
        index = _build_dataset_index(dataset_hash, df)
        st.markdown(f'### {icon("sparkles", "#F59E0B")} Automatic Standout Patterns (One-Way ANOVA)', unsafe_allow_html=True)
        findings = _mine_standout_effects(
            dataset_hash,
            df,
            tuple(index["cat_cols"]),
            tuple(index["numeric_cols"]),
        )
        if findings:
            clean_df = pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("_")} for f in findings])
            st.dataframe(clean_df, use_container_width=True, hide_index=True)
        else:
            st.info("No statistically significant categorical vs numeric group differences found (p < 0.05).")

        st.markdown("---")
        st.markdown(f'### {icon("target", "#3B82F6")} Decision-Tree Driver Rules', unsafe_allow_html=True)
        targets = index["numeric_cols"] or index["cat_cols"]
        if targets:
            target_col = st.selectbox("Select Target Metric to Explain", targets, key="insight_driver_target")
            imp_rows, rule_texts, fig = _mine_decision_tree_drivers(df, target_col)
            for rt in rule_texts:
                st.markdown(f"- {rt}")
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, key="insight_driver_fig")
            if imp_rows:
                st.dataframe(pd.DataFrame(imp_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No numeric or categorical target columns available.")

    render_auto_discovery()
