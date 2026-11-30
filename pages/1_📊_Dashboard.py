"""
📊 Dashboard — Power BI-Style Interactive Chart Builder
"""

import streamlit as st
import pandas as pd
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.chart_builder import create_chart, suggest_chart_type, CHART_SUGGESTIONS, create_correlation_heatmap
from utils.duckdb_engine import compute_numeric_kpis_duckdb, register_table
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand
from utils.session_manager import track_change

st.set_page_config(page_title="Dashboard — AutoAnalytics Pro", page_icon="📊", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("dashboard", t["accent_primary"])} Dashboard Builder', unsafe_allow_html=True)
st.markdown("*Build interactive Power BI-style charts with one click. Select columns, chart type, and aggregation — your dashboard updates instantly.*")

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
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
all_cols = df.columns.tolist()

st.markdown("---")

# ══════════════════════════════════════════════════════
# KPI Metrics Row — parallel isolated fragment (DuckDB)
# ══════════════════════════════════════════════════════

@st.fragment(parallel=True)
def render_kpi_metrics():
    st.markdown(f'### {icon("trend_up", t["accent_primary"])} Key Metrics', unsafe_allow_html=True)
    if numeric_cols:
        metrics = compute_numeric_kpis_duckdb(
            parquet_path, dataset_hash, tuple(numeric_cols), _df_fallback=df
        )
        if metrics:
            kpi_cols = st.columns(len(metrics))
            for i, m in enumerate(metrics):
                with kpi_cols[i]:
                    st.metric(
                        label=m['col'].replace('_', ' ').title(),
                        value=f"{m['mean']:,.2f}",
                        delta=f"σ {m['std']:,.2f}",
                        help=f"Mean ± Std Dev of {m['col']} (DuckDB)",
                    )

render_kpi_metrics()
st.markdown("---")

# ══════════════════════════════════════════════════════
# Chart Builder — isolated fragment + st.form batching
# ══════════════════════════════════════════════════════

@st.fragment
def render_chart_builder():
    st.markdown(f'### {icon("settings", t["accent_primary"])} Chart Builder', unsafe_allow_html=True)

    if 'chart_configs' not in st.session_state:
        st.session_state.chart_configs = [{}]

    col_add, col_clear = st.columns([1, 1])
    with col_add:
        if st.button("➕ Add Chart Widget", use_container_width=True, type="primary"):
            st.session_state.chart_configs.append({})
            track_change()
            st.rerun()
    with col_clear:
        if st.button("🗑️ Clear All Charts", use_container_width=True, type="secondary"):
            st.session_state.chart_configs = [{}]
            track_change()
            st.rerun()

    st.markdown("---")

    chart_types = ['Bar', 'Line', 'Scatter', 'Area', 'Pie', 'Donut', 'Histogram', 'Box', 'Violin', 'Heatmap']
    agg_options = ['Mean', 'Sum', 'Count', 'Min', 'Max', 'Median']

    for idx, config in enumerate(st.session_state.chart_configs):
        with st.container():
            hdr_col, del_col = st.columns([10, 1])
            with hdr_col:
                st.markdown(f"#### Chart #{idx + 1}")
            with del_col:
                if st.button("🗑️", key=f"del_{idx}", help="Remove chart widget"):
                    if len(st.session_state.chart_configs) > 1:
                        st.session_state.chart_configs.pop(idx)
                        track_change()
                        st.rerun()

            default_x = config.get("x_col", all_cols[min(idx, len(all_cols) - 1)] if all_cols else None)
            y_options = ['None'] + numeric_cols
            default_y = config.get("y_col") or ('None' if len(y_options) == 1 else y_options[min(1, len(y_options) - 1)])
            default_type = config.get("chart_type", chart_types[0])
            default_agg = config.get("agg", agg_options[0])
            color_options = ['None'] + categorical_cols
            default_color = config.get("color_col") or 'None'

            with st.form(key=f"chart_config_form_{idx}", border=False):
                conf_cols = st.columns([2, 2, 2, 1.5, 1.5, 1.3])
                with conf_cols[0]:
                    sel_x = st.selectbox(
                        "X-Axis", all_cols, key=f"x_{idx}",
                        index=all_cols.index(default_x) if default_x in all_cols else 0,
                    )
                with conf_cols[1]:
                    sel_y = st.selectbox(
                        "Y-Axis", y_options, key=f"y_{idx}",
                        index=y_options.index(default_y) if default_y in y_options else 0,
                    )
                with conf_cols[2]:
                    sel_type = st.selectbox(
                        "Chart Type", chart_types, key=f"type_{idx}",
                        index=chart_types.index(default_type) if default_type in chart_types else 0,
                    )
                with conf_cols[3]:
                    sel_agg = st.selectbox(
                        "Aggregation", agg_options, key=f"agg_{idx}",
                        index=agg_options.index(default_agg) if default_agg in agg_options else 0,
                    )
                with conf_cols[4]:
                    sel_color = st.selectbox(
                        "Color By", color_options, key=f"color_{idx}",
                        index=color_options.index(default_color) if default_color in color_options else 0,
                    )
                with conf_cols[5]:
                    st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
                    apply_chart = st.form_submit_button("Apply", use_container_width=True, type="primary")

            if apply_chart or not config:
                st.session_state.chart_configs[idx] = {
                    "x_col": sel_x,
                    "y_col": None if sel_y == 'None' else sel_y,
                    "chart_type": sel_type,
                    "agg": sel_agg,
                    "color_col": None if sel_color == 'None' else sel_color,
                }
                if apply_chart:
                    track_change()

            active_cfg = st.session_state.chart_configs[idx]
            x_col = active_cfg.get("x_col")
            y_col = active_cfg.get("y_col")
            chart_type = active_cfg.get("chart_type", "Bar")
            agg = active_cfg.get("agg", "Mean")
            color_col = active_cfg.get("color_col")

            if x_col:
                suggestion = suggest_chart_type(df, x_col, y_col)
                recommended = suggestion['charts']
                reason = suggestion['reason']

                st.markdown(f"""
                <div class="why-badge">
                    <strong>{icon("lightbulb", "#FBBF24", 16)} Suggested Charts:</strong> {', '.join(recommended)} — {reason}
                </div>
                """, unsafe_allow_html=True)

            try:
                if chart_type.lower() == 'heatmap' and y_col is None:
                    fig = create_correlation_heatmap(df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True, key=f"chart_{idx}")
                    else:
                        st.info("Need at least 2 numeric columns for a heatmap.")
                else:
                    title = f"{chart_type}: {y_col or x_col}" + (f" by {x_col}" if y_col else "")
                    fig = create_chart(
                        df, chart_type, x_col, y_col, agg, color_col,
                        title=title, parquet_path=parquet_path, dataset_hash=dataset_hash,
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"chart_{idx}")
            except Exception as e:
                st.error(f"Chart error: {str(e)}")

            st.markdown("---")

render_chart_builder()

# ══════════════════════════════════════════════════════
# Quick One-Click Charts — parallel isolated fragment
# ══════════════════════════════════════════════════════

@st.fragment(parallel=True)
def render_quick_charts():
    st.markdown(f'### {icon("lightning", t["accent_primary"])} One-Click Quick Charts', unsafe_allow_html=True)
    st.markdown("*Click any button below to instantly generate a chart — no configuration needed.*")

    qc_cols = st.columns(3)

    with qc_cols[0]:
        if len(numeric_cols) >= 2:
            if st.button("📊 Correlation Heatmap", use_container_width=True, key="qc_heatmap"):
                fig = create_correlation_heatmap(df, title="Full Correlation Matrix")
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"""
            <div class="why-badge">
                <strong>{icon("lightbulb", "#FBBF24", 16)} Why:</strong> Reveals hidden relationships between all numeric variables simultaneously.
            </div>
            """, unsafe_allow_html=True)

    with qc_cols[1]:
        if numeric_cols:
            if st.button("📈 Distribution Overview", use_container_width=True, key="qc_dist"):
                for col in numeric_cols[:4]:
                    fig = create_chart(df, 'Histogram', col, title=f"Distribution of {col}")
                    st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"""
            <div class="why-badge">
                <strong>{icon("lightbulb", "#FBBF24", 16)} Why:</strong> Understand the shape, spread, and outliers of your key numeric columns.
            </div>
            """, unsafe_allow_html=True)

    with qc_cols[2]:
        if categorical_cols and numeric_cols:
            if st.button("📦 Category Comparison", key="qc_cat", use_container_width=True):
                # Find a categorical column with < 50 unique values to avoid memory/rendering crashes
                cat = next((c for c in categorical_cols if df[c].nunique() < 50), categorical_cols[0])
                num = numeric_cols[0]
                
                # Only use color_col if cardinality is low to avoid trace explosion in Plotly
                use_color = cat if df[cat].nunique() < 50 else None
                
                fig = create_chart(df, 'Box', cat, num, color_col=use_color, 
                                 title=f"{num} by {cat}")
                st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"""
            <div class="why-badge">
                <strong>{icon("lightbulb", "#FBBF24", 16)} Why:</strong> Compare numeric distributions across categories to spot performance differences.
            </div>
            """, unsafe_allow_html=True)

render_quick_charts()

# ── Export — isolated fragment ──
st.markdown("---")

@st.fragment
def render_export():
    st.markdown(f'### {icon("download", t["accent_primary"])} Export Data', unsafe_allow_html=True)
    @st.cache_data(ttl=600, show_spinner=False)
    def get_csv_bytes(d_hash: str, _dataframe: pd.DataFrame) -> bytes:
        return _dataframe.to_csv(index=False).encode('utf-8')

    csv_bytes = get_csv_bytes(dataset_hash, df)
    st.download_button(
        "⬇️ Download Current Data as CSV",
        csv_bytes,
        file_name="autoanalytics_export.csv",
        mime="text/csv",
        use_container_width=True,
    )

render_export()

