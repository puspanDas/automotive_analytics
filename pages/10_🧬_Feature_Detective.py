"""
🧬 Feature Detective — Auto-detect dataset features, variable roles, and hidden properties.
Provides interactive analysis options for aspects not immediately visible.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.data_loader import get_column_info
from utils.automotive import detect_columns
from utils.theme_manager import apply_theme, get_current_theme, icon, icon_badge, render_sidebar_brand

st.set_page_config(page_title="Feature Detective — AutoAnalytics Pro", page_icon="🧬", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("dna", t["accent_primary"])} Feature Detective', unsafe_allow_html=True)
st.markdown("*Auto-detect every feature in your dataset — types, roles, hidden patterns, and properties you didn't know existed.*")

# ── Check for data ──
if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df

st.markdown("---")


# ══════════════════════════════════════════════════════
# HELPER FUNCTIONS — Feature Detection Engine
# ══════════════════════════════════════════════════════

def classify_variable_type(series):
    """Classify a column into a granular variable type."""
    if pd.api.types.is_bool_dtype(series):
        return "Boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Datetime"
    if pd.api.types.is_numeric_dtype(series):
        nunique = series.nunique()
        if nunique <= 2:
            return "Binary Numeric"
        if nunique <= 15 and nunique / len(series) < 0.05:
            return "Ordinal / Low-Cardinality Numeric"
        return "Continuous Numeric"
    # Object / string types
    nunique = series.dropna().nunique()
    if nunique <= 2:
        return "Binary Categorical"
    if nunique <= 20:
        return "Categorical"
    if nunique / len(series) > 0.9:
        return "ID / Unique Key"
    # Check if it looks like text (avg length > 50)
    avg_len = series.dropna().astype(str).str.len().mean()
    if avg_len > 50:
        return "Free Text"
    # Check for datetime-like strings
    sample = series.dropna().head(20)
    try:
        pd.to_datetime(sample, infer_datetime_format=True)
        return "Datetime (String)"
    except Exception:
        pass
    return "Categorical (High Cardinality)"


def detect_variable_role(col_name, series, df):
    """Heuristic-based role detection for a column."""
    name_lower = col_name.lower().replace(' ', '_')
    
    # ID detection
    if series.nunique() == len(series) and series.nunique() > 10:
        return "🔑 Identifier"
    id_keywords = ['id', 'uuid', 'key', 'index', 'code', 'number', 'no.', 'serial']
    if any(kw in name_lower for kw in id_keywords):
        if series.nunique() / len(series) > 0.8:
            return "🔑 Identifier"
    
    # Date detection
    if pd.api.types.is_datetime64_any_dtype(series):
        return "📅 Temporal"
    date_kw = ['date', 'time', 'timestamp', 'datetime', 'year', 'month', 'day']
    if any(kw in name_lower for kw in date_kw):
        return "📅 Temporal"
    
    # Target variable heuristics
    target_kw = ['target', 'label', 'class', 'outcome', 'result', 'status',
                 'severity', 'failure', 'defect', 'is_', 'has_']
    if any(kw in name_lower for kw in target_kw):
        return "🎯 Potential Target"
    
    # Grouping variable
    if not pd.api.types.is_numeric_dtype(series):
        if 2 <= series.nunique() <= 15:
            return "📊 Grouping Variable"
    
    # Measurement / feature
    if pd.api.types.is_numeric_dtype(series):
        return "📐 Measurement / Feature"
    
    return "📋 Descriptor"


def compute_skewness_info(series):
    """Compute skewness and classify distribution shape."""
    if not pd.api.types.is_numeric_dtype(series) or series.dropna().empty:
        return None, None
    skew = series.skew()
    if abs(skew) < 0.5:
        shape = "Symmetric ✅"
    elif abs(skew) < 1:
        shape = "Moderately Skewed ⚠️"
    else:
        shape = "Highly Skewed 🔴"
    return round(skew, 3), shape


def detect_outlier_count(series):
    """Count outliers using IQR method."""
    if not pd.api.types.is_numeric_dtype(series) or series.dropna().empty:
        return 0, 0.0
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    if IQR == 0:
        return 0, 0.0
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = ((series < lower) | (series > upper)).sum()
    pct = round(outliers / len(series) * 100, 1)
    return int(outliers), pct


def detect_constant_columns(df):
    """Find columns with only one unique value."""
    return [col for col in df.columns if df[col].nunique() <= 1]


def detect_near_constant_columns(df, threshold=0.95):
    """Find columns where one value dominates."""
    results = []
    for col in df.columns:
        if df[col].dropna().empty:
            continue
        top_freq = df[col].value_counts(normalize=True).iloc[0]
        if top_freq >= threshold:
            results.append((col, round(top_freq * 100, 1)))
    return results


def detect_high_correlation_pairs(df, threshold=0.85):
    """Find highly correlated numeric column pairs."""
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    if len(num_cols) < 2:
        return []
    corr_matrix = df[num_cols].corr()
    pairs = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            val = corr_matrix.iloc[i, j]
            if abs(val) >= threshold:
                pairs.append((num_cols[i], num_cols[j], round(val, 3)))
    return sorted(pairs, key=lambda x: abs(x[2]), reverse=True)


def detect_potential_targets(df):
    """Identify columns that could serve as prediction targets."""
    targets = []
    for col in df.columns:
        name_lower = col.lower().replace(' ', '_')
        score = 0
        reasons = []
        
        # Binary or low-cardinality classification target
        nunique = df[col].nunique()
        if nunique == 2:
            score += 30
            reasons.append("Binary (2 classes)")
        elif 3 <= nunique <= 10:
            score += 20
            reasons.append(f"Low cardinality ({nunique} classes)")
        
        # Name-based hints
        target_kw = ['target', 'label', 'class', 'outcome', 'result',
                     'status', 'severity', 'failure', 'defect', 'risk', 'rating', 'score']
        if any(kw in name_lower for kw in target_kw):
            score += 25
            reasons.append("Name suggests target")
        
        # Continuous numeric (regression target)
        if pd.api.types.is_numeric_dtype(df[col]) and nunique > 10:
            if 'price' in name_lower or 'cost' in name_lower or 'value' in name_lower:
                score += 20
                reasons.append("Looks like a regression target")
        
        # Not an ID column
        if df[col].nunique() == len(df):
            score -= 50
        
        if score >= 20:
            targets.append((col, score, reasons))
    
    return sorted(targets, key=lambda x: x[1], reverse=True)[:5]


# ══════════════════════════════════════════════════════
# MAIN DETECTION — Run once and cache
# ══════════════════════════════════════════════════════

@st.cache_data
def run_full_detection(_df_hash, df):
    """Run the complete feature detection pipeline. _df_hash is for cache-busting."""
    results = []
    for col in df.columns:
        series = df[col]
        var_type = classify_variable_type(series)
        role = detect_variable_role(col, series, df)
        skew_val, skew_label = compute_skewness_info(series)
        outlier_count, outlier_pct = detect_outlier_count(series)
        
        results.append({
            'column': col,
            'dtype': str(series.dtype),
            'var_type': var_type,
            'role': role,
            'unique': series.nunique(),
            'unique_pct': round(series.nunique() / len(df) * 100, 1) if len(df) > 0 else 0,
            'missing': series.isna().sum(),
            'missing_pct': round(series.isna().mean() * 100, 1),
            'skewness': skew_val,
            'skew_label': skew_label,
            'outliers': outlier_count,
            'outlier_pct': outlier_pct,
        })
    
    return results

# Cache key
_df_hash = hash((len(df), len(df.columns), tuple(df.columns), tuple(df.dtypes.astype(str))))
detection_results = run_full_detection(_df_hash, df)


# ══════════════════════════════════════════════════════
# HERO STATS
# ══════════════════════════════════════════════════════

num_cols = df.select_dtypes(include=['number']).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
dt_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
bool_cols = df.select_dtypes(include=['bool']).columns.tolist()

# Count variable types from detection results
type_counts = {}
for r in detection_results:
    vt = r['var_type']
    type_counts[vt] = type_counts.get(vt, 0) + 1

role_counts = {}
for r in detection_results:
    rl = r['role']
    role_counts[rl] = role_counts.get(rl, 0) + 1

st.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(59, 130, 246, 0.08), rgba(139, 92, 246, 0.08));
            border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 16px;
            padding: 1.5rem; margin-bottom: 1.5rem;">
    <div style="text-align:center; font-size:1.1rem; font-weight:700; color:#60A5FA; margin-bottom:1rem;">
        {icon("search", "#60A5FA", 22)} Feature Detection Complete
    </div>
    <div style="display:flex; justify-content:center; gap:2rem; flex-wrap:wrap;">
        <div style="text-align:center;">
            <div style="font-size:2rem; font-weight:800; color:#F8FAFC;">{len(df.columns)}</div>
            <div style="font-size:0.75rem; color:#94A3B8;">Total Features</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2rem; font-weight:800; color:#60A5FA;">{len(num_cols)}</div>
            <div style="font-size:0.75rem; color:#94A3B8;">Numeric</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2rem; font-weight:800; color:#8B5CF6;">{len(cat_cols)}</div>
            <div style="font-size:0.75rem; color:#94A3B8;">Categorical</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2rem; font-weight:800; color:#10B981;">{len(dt_cols) + len(bool_cols)}</div>
            <div style="font-size:0.75rem; color:#94A3B8;">DateTime / Bool</div>
        </div>
        <div style="text-align:center;">
            <div style="font-size:2rem; font-weight:800; color:#F59E0B;">{len(type_counts)}</div>
            <div style="font-size:0.75rem; color:#94A3B8;">Distinct Types</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════

tab_overview, tab_deep, tab_hidden, tab_recommend = st.tabs([
    "🔬 Feature Overview",
    "🔎 Deep Variable Inspector",
    "🕵️ Hidden Properties",
    "💡 Recommendations & Actions"
])


# ──────────────────────────────────────────────────────
# TAB 1: Feature Overview — Full detection table
# ──────────────────────────────────────────────────────

with tab_overview:
    st.markdown(f'### {icon("data_table", t["accent_primary"])} Detected Features & Variable Types', unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="why-badge">
        {icon("lightbulb", "#FBBF24", 16)} <div><strong>Auto-detected</strong> — Every column is classified by data type, 
        variable type (continuous, categorical, binary, ID, text, datetime), and inferred role 
        (target, feature, grouping, temporal, identifier).</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Build display table
    overview_data = []
    for r in detection_results:
        # Color-code variable type
        type_colors = {
            'Continuous Numeric': '🔢',
            'Binary Numeric': '⚡',
            'Ordinal / Low-Cardinality Numeric': '📊',
            'Boolean': '✅',
            'Datetime': '📅',
            'Datetime (String)': '📅',
            'Binary Categorical': '⚡',
            'Categorical': '🏷️',
            'Categorical (High Cardinality)': '🏷️',
            'ID / Unique Key': '🔑',
            'Free Text': '📝',
        }
        type_icon = type_colors.get(r['var_type'], '❓')
        
        overview_data.append({
            'Column': r['column'],
            'Data Type': r['dtype'],
            'Variable Type': f"{type_icon} {r['var_type']}",
            'Role': r['role'],
            'Unique': f"{r['unique']:,} ({r['unique_pct']}%)",
            'Missing': f"{r['missing']:,} ({r['missing_pct']}%)" if r['missing'] > 0 else "✅ None",
            'Skewness': f"{r['skewness']} ({r['skew_label']})" if r['skewness'] is not None else "—",
            'Outliers': f"{r['outliers']:,} ({r['outlier_pct']}%)" if r['outliers'] > 0 else "✅ None",
        })
    
    overview_df = pd.DataFrame(overview_data)
    st.dataframe(overview_df, use_container_width=True, height=min(400, 50 + len(overview_data) * 35))
    
    # Variable type distribution
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f'#### {icon("chart_bar", "#60A5FA", 18)} Variable Type Distribution', unsafe_allow_html=True)
        type_df = pd.DataFrame(list(type_counts.items()), columns=['Type', 'Count']).sort_values('Count', ascending=True)
        
        import plotly.express as px
        fig_types = px.bar(type_df, x='Count', y='Type', orientation='h',
                          color='Count', color_continuous_scale='Blues',
                          template='plotly_dark')
        fig_types.update_layout(
            height=300, margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False, coloraxis_showscale=False,
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        )
        st.plotly_chart(fig_types, use_container_width=True)
    
    with col2:
        st.markdown(f'#### {icon("tag", "#8B5CF6", 18)} Role Distribution', unsafe_allow_html=True)
        role_df = pd.DataFrame(list(role_counts.items()), columns=['Role', 'Count']).sort_values('Count', ascending=True)
        
        fig_roles = px.bar(role_df, x='Count', y='Role', orientation='h',
                          color='Count', color_continuous_scale='Purples',
                          template='plotly_dark')
        fig_roles.update_layout(
            height=300, margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False, coloraxis_showscale=False,
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        )
        st.plotly_chart(fig_roles, use_container_width=True)


# ──────────────────────────────────────────────────────
# TAB 2: Deep Variable Inspector — Interactive per-column
# ──────────────────────────────────────────────────────

with tab_deep:
    st.markdown(f'### {icon("eye", t["accent_primary"])} Deep Variable Inspector', unsafe_allow_html=True)
    st.markdown("*Select any column to explore properties that aren't visible from the surface.*")
    
    selected_col = st.selectbox(
        "Choose a column to inspect",
        options=df.columns.tolist(),
        key="deep_inspect_col"
    )
    
    if selected_col:
        series = df[selected_col]
        r = next(x for x in detection_results if x['column'] == selected_col)
        
        # Header card
        st.markdown(f"""
        <div style="background: rgba(17, 24, 39, 0.6); backdrop-filter: blur(12px);
                    border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 14px;
                    padding: 1.2rem; margin: 0.8rem 0;">
            <div style="font-size:1.2rem; font-weight:700; color:#F8FAFC; margin-bottom:0.5rem;">
                {icon("columns", "#60A5FA", 20)} {selected_col}
            </div>
            <div style="display:flex; gap:1rem; flex-wrap:wrap; font-size:0.85rem; color:#94A3B8;">
                <span>Type: <strong style="color:#60A5FA;">{r['var_type']}</strong></span>
                <span>•</span>
                <span>Role: <strong style="color:#8B5CF6;">{r['role']}</strong></span>
                <span>•</span>
                <span>Dtype: <strong style="color:#10B981;">{r['dtype']}</strong></span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Options for hidden properties
        st.markdown(f'#### {icon("settings", "#F59E0B", 18)} Select Analysis Options', unsafe_allow_html=True)
        st.markdown("*Choose what to detect — these properties are not automatically visible in your dataset:*")
        
        analysis_options = st.multiselect(
            "What would you like to detect?",
            options=[
                "📊 Distribution Analysis",
                "🔢 Statistical Summary",
                "📈 Skewness & Kurtosis",
                "🎯 Outlier Detection (IQR)",
                "🔗 Correlation with Other Variables",
                "🧪 Normality Test",
                "📦 Value Frequency Breakdown",
                "🔄 Missing Pattern Analysis",
            ],
            default=["📊 Distribution Analysis", "🔢 Statistical Summary"],
            key="deep_analysis_options"
        )
        
        if analysis_options:
            st.markdown("---")
            
            # Distribution Analysis
            if "📊 Distribution Analysis" in analysis_options:
                st.markdown(f'##### {icon("chart_bar", "#60A5FA", 16)} Distribution Analysis', unsafe_allow_html=True)
                if pd.api.types.is_numeric_dtype(series):
                    import plotly.figure_factory as ff
                    import plotly.graph_objects as go
                    clean = series.dropna()
                    if len(clean) > 0:
                        fig = go.Figure()
                        fig.add_trace(go.Histogram(
                            x=clean, nbinsx=50, name=selected_col,
                            marker_color='rgba(96, 165, 250, 0.6)',
                            marker_line_color='rgba(96, 165, 250, 1)',
                            marker_line_width=1
                        ))
                        fig.update_layout(
                            template='plotly_dark', height=300,
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            margin=dict(l=0, r=0, t=30, b=0),
                            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                            title=dict(text=f"Distribution of {selected_col}", font=dict(size=14, color='#94A3B8'))
                        )
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    top_vals = series.value_counts().head(20)
                    import plotly.graph_objects as go
                    fig = go.Figure(go.Bar(
                        x=top_vals.values, y=top_vals.index.astype(str),
                        orientation='h',
                        marker_color='rgba(139, 92, 246, 0.6)',
                        marker_line_color='rgba(139, 92, 246, 1)',
                        marker_line_width=1
                    ))
                    fig.update_layout(
                        template='plotly_dark', height=300,
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(l=0, r=0, t=30, b=0),
                        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', autorange='reversed'),
                        title=dict(text=f"Top Values — {selected_col}", font=dict(size=14, color='#94A3B8'))
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Statistical Summary
            if "🔢 Statistical Summary" in analysis_options:
                st.markdown(f'##### {icon("numeric", "#10B981", 16)} Statistical Summary', unsafe_allow_html=True)
                if pd.api.types.is_numeric_dtype(series):
                    stats = series.describe()
                    stat_cols = st.columns(4)
                    stat_cols[0].metric("Mean", f"{stats.get('mean', 0):.3f}")
                    stat_cols[1].metric("Std Dev", f"{stats.get('std', 0):.3f}")
                    stat_cols[2].metric("Min", f"{stats.get('min', 0):.3f}")
                    stat_cols[3].metric("Max", f"{stats.get('max', 0):.3f}")
                    
                    stat_cols2 = st.columns(4)
                    stat_cols2[0].metric("25th Percentile", f"{stats.get('25%', 0):.3f}")
                    stat_cols2[1].metric("Median (50th)", f"{stats.get('50%', 0):.3f}")
                    stat_cols2[2].metric("75th Percentile", f"{stats.get('75%', 0):.3f}")
                    stat_cols2[3].metric("IQR", f"{stats.get('75%', 0) - stats.get('25%', 0):.3f}")
                else:
                    stat_cols = st.columns(4)
                    stat_cols[0].metric("Unique Values", f"{series.nunique():,}")
                    stat_cols[1].metric("Most Frequent", str(series.mode().iloc[0]) if not series.mode().empty else "N/A")
                    stat_cols[2].metric("Top Frequency", f"{series.value_counts().iloc[0]:,}" if len(series.value_counts()) > 0 else "0")
                    stat_cols[3].metric("Missing", f"{series.isna().sum():,}")
            
            # Skewness & Kurtosis
            if "📈 Skewness & Kurtosis" in analysis_options:
                st.markdown(f'##### {icon("trend_up", "#F59E0B", 16)} Skewness & Kurtosis', unsafe_allow_html=True)
                if pd.api.types.is_numeric_dtype(series) and series.dropna().any():
                    skew_val = series.skew()
                    kurt_val = series.kurtosis()
                    
                    sk_cols = st.columns(2)
                    
                    # Skewness interpretation
                    if abs(skew_val) < 0.5:
                        skew_interp = "✅ Approximately symmetric — good for parametric tests"
                    elif abs(skew_val) < 1:
                        skew_interp = "⚠️ Moderately skewed — consider log transformation"
                    else:
                        skew_interp = "🔴 Highly skewed — strong asymmetry, transformation recommended"
                    
                    sk_cols[0].metric("Skewness", f"{skew_val:.4f}")
                    sk_cols[0].caption(skew_interp)
                    
                    # Kurtosis interpretation
                    if abs(kurt_val) < 1:
                        kurt_interp = "✅ Mesokurtic — normal-like tails"
                    elif kurt_val > 1:
                        kurt_interp = "⚠️ Leptokurtic — heavy tails, more extreme values"
                    else:
                        kurt_interp = "⚠️ Platykurtic — light tails, fewer extreme values"
                    
                    sk_cols[1].metric("Kurtosis (Excess)", f"{kurt_val:.4f}")
                    sk_cols[1].caption(kurt_interp)
                else:
                    st.info("Skewness & Kurtosis are only available for numeric columns.")
            
            # Outlier Detection
            if "🎯 Outlier Detection (IQR)" in analysis_options:
                st.markdown(f'##### {icon("alert", "#EF4444", 16)} Outlier Detection (IQR Method)', unsafe_allow_html=True)
                if pd.api.types.is_numeric_dtype(series) and series.dropna().any():
                    Q1 = series.quantile(0.25)
                    Q3 = series.quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    outlier_mask = (series < lower) | (series > upper)
                    n_outliers = outlier_mask.sum()
                    
                    o_cols = st.columns(4)
                    o_cols[0].metric("Outliers Found", f"{n_outliers:,}")
                    o_cols[1].metric("Lower Fence", f"{lower:.3f}")
                    o_cols[2].metric("Upper Fence", f"{upper:.3f}")
                    o_cols[3].metric("Outlier %", f"{n_outliers / len(series) * 100:.1f}%")
                    
                    if n_outliers > 0:
                        import plotly.graph_objects as go
                        fig = go.Figure()
                        fig.add_trace(go.Box(
                            y=series.dropna(), name=selected_col,
                            marker_color='rgba(96, 165, 250, 0.7)',
                            boxpoints='outliers',
                            jitter=0.3, pointpos=-1.5,
                            marker=dict(outliercolor='rgba(239, 68, 68, 0.8)', size=4)
                        ))
                        fig.update_layout(
                            template='plotly_dark', height=300,
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            margin=dict(l=0, r=0, t=10, b=0),
                            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Outlier detection is only available for numeric columns.")
            
            # Correlation with Other Variables
            if "🔗 Correlation with Other Variables" in analysis_options:
                st.markdown(f'##### {icon("link", "#60A5FA", 16)} Correlation with Other Variables', unsafe_allow_html=True)
                if pd.api.types.is_numeric_dtype(series) and len(num_cols) > 1:
                    corrs = df[num_cols].corr()[selected_col].drop(selected_col, errors='ignore').sort_values(key=abs, ascending=False)
                    
                    import plotly.graph_objects as go
                    colors = ['rgba(239, 68, 68, 0.7)' if v < 0 else 'rgba(16, 185, 129, 0.7)' for v in corrs.values]
                    fig = go.Figure(go.Bar(
                        x=corrs.values, y=corrs.index.astype(str),
                        orientation='h', marker_color=colors,
                    ))
                    fig.update_layout(
                        template='plotly_dark', height=max(200, len(corrs) * 30),
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(l=0, r=0, t=10, b=0),
                        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', range=[-1, 1]),
                        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', autorange='reversed'),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Correlation analysis requires a numeric column with at least one other numeric column.")
            
            # Normality Test
            if "🧪 Normality Test" in analysis_options:
                st.markdown(f'##### {icon("flask", "#8B5CF6", 16)} Normality Test', unsafe_allow_html=True)
                if pd.api.types.is_numeric_dtype(series) and len(series.dropna()) >= 8:
                    from scipy import stats as sp_stats
                    clean = series.dropna()
                    
                    # Shapiro-Wilk (sample if too large)
                    sample = clean.sample(min(5000, len(clean)), random_state=42) if len(clean) > 5000 else clean
                    stat, p_value = sp_stats.shapiro(sample)
                    
                    n_cols = st.columns(3)
                    n_cols[0].metric("Shapiro-Wilk Statistic", f"{stat:.4f}")
                    n_cols[1].metric("P-Value", f"{p_value:.6f}")
                    
                    if p_value > 0.05:
                        n_cols[2].metric("Verdict", "✅ Normal")
                        st.success("The data appears to follow a **normal distribution** (p > 0.05). Parametric tests are appropriate.")
                    else:
                        n_cols[2].metric("Verdict", "❌ Not Normal")
                        st.warning("The data does **not** follow a normal distribution (p ≤ 0.05). Consider non-parametric tests or transformations.")
                else:
                    st.info("Normality test requires a numeric column with at least 8 non-null values.")
            
            # Value Frequency Breakdown
            if "📦 Value Frequency Breakdown" in analysis_options:
                st.markdown(f'##### {icon("rows", "#10B981", 16)} Value Frequency Breakdown', unsafe_allow_html=True)
                vc = series.value_counts().head(30)
                vc_df = pd.DataFrame({'Value': vc.index.astype(str), 'Count': vc.values, 
                                      'Percentage': (vc.values / len(series) * 100).round(1)})
                st.dataframe(vc_df, use_container_width=True, height=min(350, 50 + len(vc_df) * 35))
            
            # Missing Pattern Analysis
            if "🔄 Missing Pattern Analysis" in analysis_options:
                st.markdown(f'##### {icon("alert", "#F59E0B", 16)} Missing Pattern Analysis', unsafe_allow_html=True)
                n_missing = series.isna().sum()
                total = len(series)
                
                m_cols = st.columns(3)
                m_cols[0].metric("Missing Values", f"{n_missing:,}")
                m_cols[1].metric("Missing %", f"{n_missing / total * 100:.1f}%")
                m_cols[2].metric("Present Values", f"{total - n_missing:,}")
                
                if n_missing > 0:
                    # Check if missing values correlate with other columns
                    st.markdown("**Missing value correlations with other columns:**")
                    missing_mask = series.isna().astype(int)
                    corr_with_missing = {}
                    for other_col in num_cols:
                        if other_col != selected_col:
                            try:
                                c = missing_mask.corr(df[other_col])
                                if not np.isnan(c):
                                    corr_with_missing[other_col] = round(c, 3)
                            except Exception:
                                pass
                    
                    if corr_with_missing:
                        sorted_corrs = sorted(corr_with_missing.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                        for col_name, corr_val in sorted_corrs:
                            strength = "🔴 Strong" if abs(corr_val) > 0.5 else "⚠️ Moderate" if abs(corr_val) > 0.3 else "✅ Weak"
                            st.markdown(f"- **{col_name}**: r = {corr_val} ({strength})")
                    else:
                        st.success("No significant missing value patterns detected — missingness appears random.")
                else:
                    st.success("✅ No missing values in this column!")


# ──────────────────────────────────────────────────────
# TAB 3: Hidden Properties — Things not in the dataset
# ──────────────────────────────────────────────────────

with tab_hidden:
    st.markdown(f'### {icon("eye", t["accent_primary"])} Hidden Dataset Properties', unsafe_allow_html=True)
    st.markdown("*These properties are NOT directly visible in the data but can significantly impact your analysis.*")
    
    # Hidden property detection options
    st.markdown(f"""
    <div style="background: rgba(139, 92, 246, 0.08); border: 1px solid rgba(139, 92, 246, 0.25);
                border-radius: 12px; padding: 1rem; margin-bottom: 1rem;">
        <div style="font-size:0.9rem; font-weight:600; color:#A78BFA; margin-bottom:0.3rem;">
            {icon("sparkles", "#A78BFA", 16)} What Are Hidden Properties?
        </div>
        <div style="font-size:0.8rem; color:#94A3B8; line-height:1.6;">
            These are dataset characteristics that can't be seen just by looking at the data table:
            constant columns, multicollinearity, potential target variables, near-constant columns, 
            data type mismatches, and more. Select the detections you want to run below.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    hidden_options = st.multiselect(
        "Select hidden properties to detect",
        options=[
            "🔴 Constant & Near-Constant Columns",
            "🔗 High Correlation Pairs (Multicollinearity)",
            "🎯 Potential Target Variables",
            "📐 Data Type Mismatches",
            "🔑 Auto-detected ID Columns",
            "📊 Feature Importance Proxy (Variance)",
            "🔄 Duplicate Row Analysis",
            "🏷️ Automotive Column Detection",
        ],
        default=[
            "🔴 Constant & Near-Constant Columns",
            "🔗 High Correlation Pairs (Multicollinearity)",
            "🎯 Potential Target Variables",
        ],
        key="hidden_property_options"
    )
    
    if hidden_options:
        st.markdown("---")
        
        # Constant & Near-Constant Columns
        if "🔴 Constant & Near-Constant Columns" in hidden_options:
            st.markdown(f'##### {icon("alert", "#EF4444", 16)} Constant & Near-Constant Columns', unsafe_allow_html=True)
            
            const_cols = detect_constant_columns(df)
            near_const = detect_near_constant_columns(df, threshold=0.95)
            
            if const_cols:
                st.error(f"**{len(const_cols)} constant column(s) found** — these provide zero information and should be removed:")
                for c in const_cols:
                    val = df[c].dropna().iloc[0] if not df[c].dropna().empty else "N/A"
                    st.markdown(f"  - `{c}` → value: **{val}**")
            else:
                st.success("✅ No constant columns found.")
            
            if near_const:
                st.warning(f"**{len(near_const)} near-constant column(s) found** — dominated by a single value:")
                for c, pct in near_const:
                    if c not in const_cols:
                        st.markdown(f"  - `{c}` → top value covers **{pct}%** of rows")
            else:
                st.success("✅ No near-constant columns found.")
        
        # High Correlation Pairs
        if "🔗 High Correlation Pairs (Multicollinearity)" in hidden_options:
            st.markdown(f'##### {icon("link", "#F59E0B", 16)} High Correlation Pairs (Multicollinearity)', unsafe_allow_html=True)
            
            threshold = st.slider("Correlation threshold", 0.5, 1.0, 0.85, 0.05, key="corr_threshold")
            pairs = detect_high_correlation_pairs(df, threshold)
            
            if pairs:
                st.warning(f"**{len(pairs)} highly correlated pair(s)** found — consider removing one from each pair to avoid multicollinearity:")
                pair_data = [{'Column A': a, 'Column B': b, 'Correlation': corr,
                              'Strength': '🔴 Very High' if abs(corr) > 0.95 else '⚠️ High'}
                             for a, b, corr in pairs]
                st.dataframe(pd.DataFrame(pair_data), use_container_width=True)
                
                # Correlation heatmap for correlated features
                correlated_cols = list(set([p[0] for p in pairs] + [p[1] for p in pairs]))
                if len(correlated_cols) >= 2:
                    import plotly.figure_factory as ff
                    corr_matrix = df[correlated_cols].corr()
                    fig = ff.create_annotated_heatmap(
                        z=corr_matrix.values.round(2),
                        x=correlated_cols, y=correlated_cols,
                        colorscale='RdBu_r', showscale=True
                    )
                    fig.update_layout(
                        template='plotly_dark', height=400,
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(l=0, r=0, t=30, b=0),
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.success(f"✅ No column pairs with correlation ≥ {threshold} found.")
        
        # Potential Target Variables
        if "🎯 Potential Target Variables" in hidden_options:
            st.markdown(f'##### {icon("sparkles", "#10B981", 16)} Potential Target Variables', unsafe_allow_html=True)
            
            targets = detect_potential_targets(df)
            if targets:
                st.markdown("Based on column names, cardinality, and data patterns, these columns are likely **prediction targets**:")
                for col_name, score, reasons in targets:
                    confidence = "🟢 High" if score >= 40 else "🟡 Medium" if score >= 25 else "🟠 Low"
                    st.markdown(f"""
                    <div style="background: rgba(17, 24, 39, 0.5); border: 1px solid rgba(16, 185, 129, 0.2);
                                border-radius: 10px; padding: 0.8rem; margin: 0.4rem 0;">
                        <div style="font-weight:600; color:#F8FAFC; font-size:0.9rem;">
                            🎯 {col_name} <span style="color:#94A3B8; font-size:0.75rem;">— Confidence: {confidence} (Score: {score})</span>
                        </div>
                        <div style="color:#94A3B8; font-size:0.8rem; margin-top:0.3rem;">
                            Reasons: {', '.join(reasons)}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No obvious target variables detected. You can manually select one in the ML Playground page.")
        
        # Data Type Mismatches
        if "📐 Data Type Mismatches" in hidden_options:
            st.markdown(f'##### {icon("alert", "#F59E0B", 16)} Data Type Mismatches', unsafe_allow_html=True)
            
            mismatches = []
            for col in df.columns:
                series = df[col]
                if series.dtype == 'object':
                    # Check if it could be numeric
                    try:
                        converted = pd.to_numeric(series.dropna(), errors='coerce')
                        success_rate = converted.notna().sum() / max(len(series.dropna()), 1)
                        if success_rate > 0.8:
                            mismatches.append((col, 'object', 'numeric', f"{success_rate*100:.0f}% convertible"))
                    except Exception:
                        pass
                    
                    # Check if it could be datetime
                    try:
                        sample = series.dropna().head(50)
                        converted = pd.to_datetime(sample, infer_datetime_format=True, errors='coerce')
                        success_rate = converted.notna().sum() / max(len(sample), 1)
                        if success_rate > 0.8:
                            mismatches.append((col, 'object', 'datetime', f"{success_rate*100:.0f}% convertible"))
                    except Exception:
                        pass
            
            if mismatches:
                st.warning(f"**{len(mismatches)} potential type mismatch(es)** — these columns might perform better with a different data type:")
                mm_df = pd.DataFrame(mismatches, columns=['Column', 'Current Type', 'Suggested Type', 'Confidence'])
                st.dataframe(mm_df, use_container_width=True)
            else:
                st.success("✅ All columns appear to have appropriate data types.")
        
        # ID Columns
        if "🔑 Auto-detected ID Columns" in hidden_options:
            st.markdown(f'##### {icon("tag", "#60A5FA", 16)} Auto-detected ID Columns', unsafe_allow_html=True)
            
            id_cols = [r['column'] for r in detection_results if 'Identifier' in r['role'] or 'ID' in r['var_type']]
            if id_cols:
                st.info(f"**{len(id_cols)} ID/key column(s)** detected — these should typically be excluded from ML models:")
                for c in id_cols:
                    st.markdown(f"  - `{c}` — {df[c].nunique():,} unique values")
            else:
                st.success("✅ No ID columns detected.")
        
        # Feature Importance Proxy
        if "📊 Feature Importance Proxy (Variance)" in hidden_options:
            st.markdown(f'##### {icon("chart_bar", "#8B5CF6", 16)} Feature Importance Proxy (Variance-based)', unsafe_allow_html=True)
            
            if num_cols:
                variances = df[num_cols].var().sort_values(ascending=False)
                # Normalize
                if variances.max() > 0:
                    norm_var = (variances / variances.max() * 100).round(1)
                else:
                    norm_var = variances
                
                import plotly.graph_objects as go
                fig = go.Figure(go.Bar(
                    x=norm_var.values, y=norm_var.index.astype(str),
                    orientation='h',
                    marker_color='rgba(139, 92, 246, 0.6)',
                    marker_line_color='rgba(139, 92, 246, 1)',
                    marker_line_width=1
                ))
                fig.update_layout(
                    template='plotly_dark', height=max(250, len(norm_var) * 28),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=0, r=0, t=10, b=0),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Relative Variance (%)'),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', autorange='reversed'),
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Higher variance suggests greater information content. Near-zero variance columns can often be dropped.")
            else:
                st.info("No numeric columns available for variance analysis.")
        
        # Duplicate Row Analysis
        if "🔄 Duplicate Row Analysis" in hidden_options:
            st.markdown(f'##### {icon("rows", "#10B981", 16)} Duplicate Row Analysis', unsafe_allow_html=True)
            
            n_dupes = df.duplicated().sum()
            total = len(df)
            
            d_cols = st.columns(3)
            d_cols[0].metric("Duplicate Rows", f"{n_dupes:,}")
            d_cols[1].metric("Duplicate %", f"{n_dupes / total * 100:.1f}%")
            d_cols[2].metric("Unique Rows", f"{total - n_dupes:,}")
            
            if n_dupes > 0:
                with st.expander("Show duplicate rows"):
                    st.dataframe(df[df.duplicated(keep=False)].head(50), use_container_width=True)
        
        # Automotive Column Detection
        if "🏷️ Automotive Column Detection" in hidden_options:
            st.markdown(f'##### {icon("car", "#EF4444", 16)} Automotive Column Detection', unsafe_allow_html=True)
            
            detected = detect_columns(df)
            if detected:
                st.success(f"**{len(detected)} automotive-relevant column(s)** detected:")
                auto_data = [{'Automotive Field': field.replace('_', ' ').title(), 
                              'Mapped Column': col_name}
                             for field, col_name in detected.items()]
                st.dataframe(pd.DataFrame(auto_data), use_container_width=True)
            else:
                st.info("No automotive-specific columns detected. This dataset may not be automotive-related.")


# ──────────────────────────────────────────────────────
# TAB 4: Recommendations & Actions
# ──────────────────────────────────────────────────────

with tab_recommend:
    st.markdown(f'### {icon("lightbulb", "#F59E0B")} Smart Recommendations', unsafe_allow_html=True)
    st.markdown("*Based on the detected features, here are actionable suggestions for your analysis.*")
    
    recommendations = []
    
    # Check for high missing columns
    high_missing = [r for r in detection_results if r['missing_pct'] > 20]
    if high_missing:
        recommendations.append({
            'priority': '🔴 High',
            'category': 'Data Quality',
            'issue': f"{len(high_missing)} column(s) have >20% missing values",
            'columns': ', '.join([r['column'] for r in high_missing]),
            'action': 'Consider imputation or removal. Use the Data Explorer cleaning tab.',
        })
    
    # Check for constant columns
    const_cols = detect_constant_columns(df)
    if const_cols:
        recommendations.append({
            'priority': '🔴 High',
            'category': 'Feature Selection',
            'issue': f"{len(const_cols)} constant column(s) provide zero information",
            'columns': ', '.join(const_cols),
            'action': 'Drop these columns before modeling.',
        })
    
    # Check for highly skewed numeric columns
    skewed = [r for r in detection_results if r['skewness'] is not None and abs(r['skewness']) > 2]
    if skewed:
        recommendations.append({
            'priority': '⚠️ Medium',
            'category': 'Data Transform',
            'issue': f"{len(skewed)} column(s) are highly skewed (|skew| > 2)",
            'columns': ', '.join([r['column'] for r in skewed]),
            'action': 'Apply log, sqrt, or Box-Cox transformation for better model performance.',
        })
    
    # Check for outlier-heavy columns
    outlier_heavy = [r for r in detection_results if r['outlier_pct'] > 5]
    if outlier_heavy:
        recommendations.append({
            'priority': '⚠️ Medium',
            'category': 'Outliers',
            'issue': f"{len(outlier_heavy)} column(s) have >5% outliers",
            'columns': ', '.join([r['column'] for r in outlier_heavy]),
            'action': 'Investigate outliers — they may be errors or valuable edge cases.',
        })
    
    # Check for multicollinearity
    corr_pairs = detect_high_correlation_pairs(df, 0.9)
    if corr_pairs:
        recommendations.append({
            'priority': '⚠️ Medium',
            'category': 'Multicollinearity',
            'issue': f"{len(corr_pairs)} column pair(s) with correlation > 0.9",
            'columns': ', '.join([f"{a}↔{b}" for a, b, _ in corr_pairs[:3]]),
            'action': 'Remove one from each pair for linear models to avoid instability.',
        })
    
    # Check for potential targets
    targets = detect_potential_targets(df)
    if targets:
        recommendations.append({
            'priority': '💡 Insight',
            'category': 'ML Readiness',
            'issue': f"Detected {len(targets)} potential target variable(s)",
            'columns': ', '.join([t[0] for t in targets]),
            'action': 'Head to ML Playground to build predictive models.',
        })
    
    # ID columns warning
    id_cols = [r['column'] for r in detection_results if 'Identifier' in r['role'] or 'ID' in r['var_type']]
    if id_cols:
        recommendations.append({
            'priority': '💡 Insight',
            'category': 'Feature Selection',
            'issue': f"{len(id_cols)} ID column(s) should be excluded from modeling",
            'columns': ', '.join(id_cols),
            'action': 'Exclude these when building ML models — they add noise, not signal.',
        })
    
    # No issues
    if not recommendations:
        st.success("🎉 **Your dataset looks great!** No major issues detected. You're ready to analyze.")
    else:
        # Display as premium cards
        for rec in recommendations:
            border_color = '#EF4444' if '🔴' in rec['priority'] else '#F59E0B' if '⚠️' in rec['priority'] else '#60A5FA'
            st.markdown(f"""
            <div style="background: rgba(17, 24, 39, 0.5); 
                        border-left: 3px solid {border_color}; border-radius: 0 10px 10px 0;
                        padding: 1rem; margin: 0.5rem 0;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                    <span style="font-weight:700; color:#F8FAFC; font-size:0.9rem;">
                        {rec['priority']} {rec['category']}
                    </span>
                </div>
                <div style="color:#D1D5DB; font-size:0.85rem; margin-bottom:0.3rem;">
                    {rec['issue']}
                </div>
                <div style="color:#94A3B8; font-size:0.78rem; margin-bottom:0.3rem;">
                    Columns: <code>{rec['columns']}</code>
                </div>
                <div style="color:#60A5FA; font-size:0.8rem; font-weight:500;">
                    → {rec['action']}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Quick actions
    st.markdown("---")
    st.markdown(f'#### {icon("rocket", "#F59E0B", 18)} Quick Actions', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.page_link("pages/2_🔍_Data_Explorer.py", label="🔍 Open Data Explorer", use_container_width=True)
    with col2:
        st.page_link("pages/9_🚀_ML_Playground.py", label="🚀 Open ML Playground", use_container_width=True)
    with col3:
        st.page_link("pages/5_🛠️_Smart_Data_Fixer.py", label="🛠️ Open Smart Fixer", use_container_width=True)


# Footer
st.markdown("---")
st.markdown(f"""
<div style="text-align: center; color: #475569; font-size: 0.75rem; padding: 1rem 0;
            border-top: 1px solid rgba(255,255,255,0.05);">
    Feature Detective v1.0 • AutoAnalytics Pro • Smart Dataset Profiling & Variable Detection
</div>
""", unsafe_allow_html=True)
