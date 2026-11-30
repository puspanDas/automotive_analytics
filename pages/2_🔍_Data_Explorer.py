"""
🔍 Data Explorer — Interactive data table, column profiling, and one-click data cleaning.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.breeze_engine import detect_cleaning_issues, apply_cleaning, assess_data_quality
from utils.chart_builder import create_distribution_chart
from utils.data_loader import get_column_info
from utils.duckdb_engine import filter_parquet_duckdb, register_table
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand
from utils.session_manager import track_change

st.set_page_config(page_title="Data Explorer — AutoAnalytics Pro", page_icon="🔍", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("search", t["accent_primary"])} Data Explorer', unsafe_allow_html=True)
st.markdown("*Profile, filter, and clean your data — all in one place. One-click cleaning fixes common issues instantly.*")

# ── Check for data ──
if st.session_state.get('df') is None:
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
dataset_hash = st.session_state.get("dataset_hash") or ""

st.markdown("---")

# ══════════════════════════════════════════════════════
# Tab Layout
# ══════════════════════════════════════════════════════

tab_data, tab_profile, tab_clean, tab_filter = st.tabs([
    "📋 Data Table",
    "📊 Column Profiler",
    "🧹 One-Click Cleaning",
    "🔽 Filter Builder"
])

# ──────────────────────────────────────────────────────
# TAB 1: Data Table
# ──────────────────────────────────────────────────────

with tab_data:
    @st.fragment
    def render_data_table_tab():
        st.markdown(f'### {icon("data_table", t["accent_primary"])} Full Data Table', unsafe_allow_html=True)

        # Quick stats
        cols = st.columns(4)
        cols[0].metric("Rows", f"{len(df):,}")
        cols[1].metric("Columns", f"{len(df.columns)}")
        cols[2].metric("Missing Cells", f"{df.isna().sum().sum():,}")
        cols[3].metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")

        # Searchable table via DuckDB (multi-threaded outside Python GIL)
        search = st.text_input("🔍 Search across all columns", "", placeholder="Type to search...")

        display_df = df
        if search:
            display_df = filter_parquet_duckdb(
                parquet_path,
                dataset_hash,
                global_search=search,
                all_columns=tuple(str(c) for c in df.columns),
                _df_fallback=df,
            )
            st.info(f"Found **{len(display_df):,}** matching rows")

        st.dataframe(display_df, use_container_width=True, height=500)

        # Download
        csv = display_df.to_csv(index=False)
        st.download_button("⬇️ Download Displayed Data", csv, "filtered_data.csv", "text/csv", use_container_width=True)

    render_data_table_tab()

# ──────────────────────────────────────────────────────
# TAB 2: Column Profiler
# ──────────────────────────────────────────────────────

with tab_profile:
    @st.fragment(parallel=True)
    def render_column_profiler_tab():
        st.markdown(f'### {icon("chart_bar", t["accent_primary"])} Column-Level Profiling', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="why-badge">
            <strong>{icon("lightbulb", "#FBBF24", 16)} Why use this:</strong> Understanding each column's distribution, missing data, and statistical properties 
            is the foundation of reliable analysis. Spot data quality issues before they affect your insights.
        </div>
        """, unsafe_allow_html=True)

        col_info = get_column_info(df)

        summary_data = []
        for info in col_info:
            summary_data.append({
                'Column': info['column'],
                'Type': info['category'].title(),
                'Non-Null': f"{info['non_null']:,}",
                'Missing': f"{info['null_count']:,} ({info['null_pct']}%)",
                'Unique': f"{info['unique']:,} ({info['unique_pct']}%)",
                'DType': info['dtype'],
            })

        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

        st.markdown("---")

        # Detailed column explorer
        st.markdown(f'### {icon("search", t["accent_primary"])} Detailed Column View', unsafe_allow_html=True)
        selected_col = st.selectbox("Select a column to explore", df.columns.tolist())

        if selected_col:
            c1, c2 = st.columns([1, 1])

            with c1:
                st.markdown(f"**Column: `{selected_col}`**")

                col_data = df[selected_col]
                stats_dict = {
                    'Data Type': str(col_data.dtype),
                    'Non-Null Count': f"{col_data.notna().sum():,}",
                    'Missing': f"{col_data.isna().sum():,} ({col_data.isna().mean()*100:.1f}%)",
                    'Unique Values': f"{col_data.nunique():,}",
                }

                if pd.api.types.is_numeric_dtype(col_data):
                    stats_dict.update({
                        'Mean': f"{col_data.mean():.4f}",
                        'Std Dev': f"{col_data.std():.4f}",
                        'Min': f"{col_data.min():.4f}",
                        '25th Percentile': f"{col_data.quantile(0.25):.4f}",
                        'Median': f"{col_data.median():.4f}",
                        '75th Percentile': f"{col_data.quantile(0.75):.4f}",
                        'Max': f"{col_data.max():.4f}",
                        'Skewness': f"{col_data.skew():.4f}",
                        'Kurtosis': f"{col_data.kurtosis():.4f}",
                    })

                st.table(pd.DataFrame(list(stats_dict.items()), columns=['Statistic', 'Value']))

            with c2:
                if pd.api.types.is_numeric_dtype(col_data):
                    fig = create_distribution_chart(col_data)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    vc = col_data.value_counts().head(15)
                    st.bar_chart(vc)
                    st.caption(f"Top {min(15, len(vc))} values")

    render_column_profiler_tab()

# ──────────────────────────────────────────────────────
# TAB 3: One-Click Data Cleaning
# ──────────────────────────────────────────────────────

with tab_clean:
    st.markdown(f'### {icon("clean", t["accent_primary"])} One-Click Data Cleaning', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="why-badge">
        <strong>{icon("lightbulb", "#FBBF24", 16)} Why use this:</strong> Dirty data leads to misleading analysis. This tool automatically detects 
        missing values, duplicates, outliers, whitespace issues, and type mismatches — then fixes them all with one click.
    </div>
    """, unsafe_allow_html=True)
    
    # Data Quality Score
    quality = assess_data_quality(df)
    
    st.markdown(f'#### {icon("chart_bar", t["accent_primary"], 18)} Data Quality Score', unsafe_allow_html=True)
    qc_cols = st.columns(5)
    
    score_color = t['accent_success'] if quality['overall'] >= 80 else t['accent_primary'] if quality['overall'] >= 60 else t['accent_danger']
    
    qc_cols[0].markdown(f"""
    <div class="metric-card" style="border-color: {score_color};">
        <div class="metric-value" style="color: {score_color};">{quality['overall']:.0f}%</div>
        <div class="metric-label">Overall Score</div>
    </div>
    """, unsafe_allow_html=True)
    
    qc_cols[1].metric("Completeness", f"{quality['completeness']:.0f}%")
    qc_cols[2].metric("Uniqueness", f"{quality['uniqueness']:.0f}%")
    qc_cols[3].metric("Consistency", f"{quality['consistency']:.0f}%")
    qc_cols[4].metric("Validity", f"{quality['validity']:.0f}%")
    
    st.markdown("---")
    
    # Detect issues
    issues = detect_cleaning_issues(df)
    
    if not issues:
        st.success("🎉 **Your data is clean!** No issues detected.")
    else:
        st.markdown(f"#### ⚠️ {len(issues)} Issues Detected")
        
        # Show issues
        for issue in issues:
            with st.expander(f"{issue['icon']} {issue['title']} — {issue['description']}", expanded=True):
                st.markdown(f"**Suggested Fix:** {issue['action']}")
                if 'columns' in issue:
                    st.markdown(f"**Affected Columns:** `{'`, `'.join(issue['columns'][:10])}`")
        
        st.markdown("---")
        
        # One-Click Clean All
        col_clean1, col_clean2 = st.columns([2, 1])
        
        with col_clean1:
            st.markdown("#### 🚀 One-Click Fix")
            st.markdown("Click below to automatically fix **all** detected issues at once.")
        
        with col_clean2:
            if st.button("⚡ FIX ALL ISSUES", use_container_width=True, type="primary"):
                with st.spinner("🔧 Cleaning your data..."):
                    # Lazy copy: save original only on first clean (avoids doubling RAM at load)
                    if st.session_state.get('original_df') is None:
                        st.session_state.original_df = df.copy()
                    
                    cleaned_df, log = apply_cleaning(df, issues)
                    
                    new_pq, new_hash = register_table(
                        cleaned_df,
                        table_name="dataset",
                        dataset_name=st.session_state.get("dataset_name") or "dataset",
                    )
                    st.session_state.df = cleaned_df
                    st.session_state.parquet_path = new_pq
                    st.session_state.dataset_hash = new_hash
                    st.session_state.cleaning_applied = True
                    st.session_state._sidebar_stats = None  # invalidate cached stats
                    track_change()
                    
                    st.success("✅ **Data Cleaned Successfully!**")
                    
                    for entry in log:
                        st.markdown(f"""
                        <div class="cleaning-result">{entry}</div>
                        """, unsafe_allow_html=True)
                    
                    # Show before/after
                    bc1, bc2 = st.columns(2)
                    bc1.metric("Rows Before", f"{len(df):,}")
                    bc2.metric("Rows After", f"{len(cleaned_df):,}")
                    
                    st.info("💡 Navigate to other pages — they will use the cleaned data automatically.")
                    st.rerun()
        
        # Individual fix options
        st.markdown("---")
        st.markdown("#### 🔧 Or Fix Individual Issues")
        
        for i, issue in enumerate(issues):
            col_i1, col_i2 = st.columns([3, 1])
            with col_i1:
                st.markdown(f"{issue['icon']} **{issue['title']}**: {issue['action']}")
            with col_i2:
                if st.button(f"Fix", key=f"fix_{i}", use_container_width=True):
                    with st.spinner("Fixing..."):
                        # Lazy copy: save original only on first clean
                        if st.session_state.get('original_df') is None:
                            st.session_state.original_df = df.copy()
                        
                        cleaned_df, log = apply_cleaning(df, [issue])
                        new_pq, new_hash = register_table(
                            cleaned_df,
                            table_name="dataset",
                            dataset_name=st.session_state.get("dataset_name") or "dataset",
                        )
                        st.session_state.df = cleaned_df
                        st.session_state.parquet_path = new_pq
                        st.session_state.dataset_hash = new_hash
                        st.session_state._sidebar_stats = None  # invalidate cached stats
                        track_change()
                        for entry in log:
                            st.success(entry)
                        st.rerun()
    
    # Restore original
    if st.session_state.get('cleaning_applied') and st.session_state.get('original_df') is not None:
        st.markdown("---")
        if st.button("↩️ Restore Original Data", use_container_width=True, type="secondary"):
            restored_df = st.session_state.original_df.copy()
            new_pq, new_hash = register_table(
                restored_df,
                table_name="dataset",
                dataset_name=st.session_state.get("dataset_name") or "dataset",
            )
            st.session_state.df = restored_df
            st.session_state.parquet_path = new_pq
            st.session_state.dataset_hash = new_hash
            st.session_state.cleaning_applied = False
            st.session_state._sidebar_stats = None  # invalidate cached stats
            st.success("✅ Original data restored!")
            st.rerun()

# ──────────────────────────────────────────────────────
# TAB 4: Filter Builder (st.form + DuckDB Parquet Query)
# ──────────────────────────────────────────────────────

with tab_filter:
    @st.fragment
    def render_filter_builder():
        st.markdown(f'### {icon("filter", t["accent_primary"])} Interactive Filter Builder', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="why-badge">
            <strong>{icon("lightbulb", "#FBBF24", 16)} Why use this:</strong> Focus your analysis on specific segments — filter by vehicle type, date range, 
            mileage bracket, or any combination. Filters run multi-threaded in DuckDB over Parquet without rerunning on every click.
        </div>
        """, unsafe_allow_html=True)

        filter_cols = st.multiselect("Select columns to filter by", df.columns.tolist(), key="explorer_filter_cols")

        numeric_filters = []
        categorical_filters = []
        text_filters = []
        active_filters = 0

        if filter_cols:
            with st.form("filter_builder_form"):
                for col in filter_cols:
                    st.markdown(f"**Filter: `{col}`**")

                    if pd.api.types.is_numeric_dtype(df[col]):
                        min_val = float(df[col].min())
                        max_val = float(df[col].max())

                        if min_val < max_val:
                            range_val = st.slider(
                                f"Range for {col}",
                                min_val, max_val, (min_val, max_val),
                                key=f"filter_slider_{col}",
                            )
                            if range_val != (min_val, max_val):
                                numeric_filters.append((col, float(range_val[0]), float(range_val[1])))
                                active_filters += 1
                    else:
                        unique_vals = df[col].dropna().astype(str).unique().tolist()
                        if len(unique_vals) <= 50:
                            selected = st.multiselect(
                                f"Select values for {col}",
                                unique_vals,
                                default=unique_vals,
                                key=f"filter_multi_{col}",
                            )
                            if len(selected) < len(unique_vals):
                                categorical_filters.append((col, tuple(selected)))
                                active_filters += 1
                        else:
                            search_val = st.text_input(f"Search in {col}", key=f"filter_search_{col}")
                            if search_val:
                                text_filters.append((col, search_val))
                                active_filters += 1

                st.form_submit_button("🔍 Run DuckDB Filter", type="primary", use_container_width=True)

        filtered_df = filter_parquet_duckdb(
            parquet_path,
            dataset_hash,
            numeric_filters=tuple(numeric_filters),
            categorical_filters=tuple(categorical_filters),
            text_filters=tuple(text_filters),
            _df_fallback=df,
        )

        st.markdown("---")

        st.markdown(f"**Filtered Results:** {len(filtered_df):,} rows ({active_filters} active filters)")
        st.dataframe(filtered_df.head(200), use_container_width=True, height=400)

        col_apply, col_dl = st.columns(2)
        with col_apply:
            if active_filters > 0:
                if st.button("✅ Apply Filter to All Pages", use_container_width=True, type="primary"):
                    new_pq, new_hash = register_table(
                        filtered_df,
                        table_name="dataset",
                        dataset_name=st.session_state.get("dataset_name") or "dataset",
                    )
                    st.session_state.df = filtered_df
                    st.session_state.parquet_path = new_pq
                    st.session_state.dataset_hash = new_hash
                    st.session_state._sidebar_stats = None
                    st.success(f"✅ Filtered data applied! {len(filtered_df):,} rows.")
                    st.rerun()

        with col_dl:
            csv = filtered_df.to_csv(index=False)
            st.download_button("⬇️ Download Filtered Data", csv, "filtered_data.csv", "text/csv", use_container_width=True)

    render_filter_builder()
