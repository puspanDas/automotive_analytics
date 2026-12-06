"""
🤖 Breeze AI — Automated data intelligence engine.
One-click full analysis: summary, correlations, anomalies, insights, predictive verdicts, and omni-chart builder.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys
import time
import requests
import plotly.express as px

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


# ══════════════════════════════════════════════════════
# AI Hybrid Summary Explainer — Token-Efficient Briefing
# ══════════════════════════════════════════════════════

def _condense_results_for_llm(results):
    """Condense locally-computed Breeze AI results into a tiny text summary.
    This produces ~100-150 tokens of input — enough context for a professional
    executive briefing without sending any raw data or full statistics.
    """
    parts = []

    # Quality
    q = results.get('data_quality')
    if q and isinstance(q, dict) and not q.get('_guardian_error'):
        parts.append(f"Quality:{q['overall']:.0f}% (complete:{q['completeness']:.0f}%,unique:{q['uniqueness']:.0f}%,valid:{q['validity']:.0f}%)")

    # Anomalies
    a = results.get('anomalies')
    if a and isinstance(a, dict) and not a.get('_guardian_error'):
        parts.append(f"Anomalies:{a.get('count',0)} rows flagged")
        details = a.get('details', [])
        if details:
            top = details[:3]
            cols_str = ", ".join(f"{d['column']}({d['outlier_count']})" for d in top)
            parts.append(f"TopOutlierCols: {cols_str}")

    # Correlations
    c = results.get('correlations')
    if c and isinstance(c, dict) and not c.get('_guardian_error'):
        pairs = c.get('strong_pairs', [])
        if pairs:
            top_pair = pairs[0]
            parts.append(f"StrongestCorr: {top_pair['col1']}<->{top_pair['col2']} r={top_pair['correlation']}")
            parts.append(f"TotalStrongCorrs: {len(pairs)}")

    # Verdict
    v = results.get('verdict')
    if v and isinstance(v, dict) and v.get('status') == 'success':
        imps = v.get('importances', [])
        if imps:
            top_feat = imps[0]['feature']
            parts.append(f"TopPredictor: {top_feat}({imps[0]['importance']:.2f})")

    # Insights count
    ins = results.get('insights')
    if ins and isinstance(ins, list):
        warnings = sum(1 for i in ins if i.get('severity') == 'warning')
        parts.append(f"Insights:{len(ins)} found({warnings} warnings)")

    return "; ".join(parts)


def _call_briefing_api(condensed_text):
    """Generate a 2-bullet executive briefing via Gemini or OpenAI API.
    Falls back gracefully if no API key is configured.
    """
    prompt = (
        f"Data analysis results: {condensed_text}\n"
        f"Write exactly 2 concise executive bullet points summarizing the key findings. "
        f"Be professional and actionable. No intro, no greeting. Just 2 bullets."
    )

    gemini_key = ""
    openai_key = ""
    try:
        gemini_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
        openai_key = st.secrets.get("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    except Exception:
        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        openai_key = os.environ.get("OPENAI_API_KEY", "")

    if gemini_key:
        last_err = ""
        for model_name in ("gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                data = {"contents": [{"parts": [{"text": prompt}]}]}
                resp = requests.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json=data,
                    timeout=30,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    try:
                        return result['candidates'][0]['content']['parts'][0]['text']
                    except (KeyError, IndexError):
                        return "⚠️ Gemini returned an unexpected response format."
                last_err = f"HTTP {resp.status_code}"
            except Exception as e:
                last_err = str(e).replace(gemini_key, "***")
        return f"⚠️ Gemini API unavailable ({last_err})."

    if openai_key:
        try:
            import openai
            client = openai.OpenAI(api_key=openai_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            return f"⚠️ OpenAI Error: {str(e)}"

    return "⚠️ No `GEMINI_API_KEY` or `OPENAI_API_KEY` configured. Add one in `.streamlit/secrets.toml` or environment variables."

from utils.breeze_engine import (
    run_full_analysis, generate_summary, find_correlations,
    detect_anomalies, generate_insights, suggest_charts, assess_data_quality
)
from utils.chart_builder import create_correlation_heatmap, create_chart, build_omni_chart, _build_chart_colors, _get_theme_colors
from utils.cache_guardian import guardian

from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand

st.set_page_config(page_title="Breeze AI — AutoAnalytics Pro", page_icon="🤖", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("brain", t["accent_primary"])} Breeze AI — Automated Intelligence', unsafe_allow_html=True)
st.markdown("*One click. Instant insights. Breeze AI scans your dataset, runs predictive models, and surfaces the most important findings.*")

# ── Check for data ──
if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df
is_auto = st.session_state.get('is_automotive_data', False)

st.markdown("---")

# Main Layout
tab_ai, tab_omni = st.tabs(["🧠 One-Click Analysis & Verdict", "🎨 Omni-Chart Builder"])

# ══════════════════════════════════════════════════════
# TAB 1: ONE-CLICK FULL ANALYSIS
# ══════════════════════════════════════════════════════
with tab_ai:
    st.markdown(f"""
    <div class="hero-section" style="padding: 1.5rem 2rem;">
        <div style="display: flex; align-items: center; gap: 1rem;">
            <div style="font-size: 3rem;">🎯</div>
            <div>
                <div style="font-size: 1.3rem; font-weight: 700; color: {t['text_primary']};">Executive Prediction Engine</div>
                <div style="font-size: 0.9rem; color: {t['text_secondary']};">
                    Select a target variable below (e.g., Price, Sales) to discover exactly what drives it. 
                    Breeze AI will train a Random Forest model in the background and generate a final verdict for your team.
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    with col1:
        target_col = st.selectbox(
            "🎯 Select a Target Variable for Predictive Analysis (Optional)", 
            ['-- No Target (Unsupervised) --'] + list(df.columns)
        )
    
    target_val = target_col if target_col != '-- No Target (Unsupervised) --' else None

    run_full = st.button("🚀 ANALYZE EVERYTHING", use_container_width=True, type="primary")

    if run_full:
        progress_bar = st.progress(0, text="🔍 Initializing Breeze AI (CacheGuardian active)...")
        
        progress_bar.progress(15, text="📋 Generating statistical summary & clustering...")
        time.sleep(0.3)
        
        progress_bar.progress(35, text="🔗 Computing correlation matrices...")
        time.sleep(0.3)
        
        progress_bar.progress(55, text="🔍 Running anomaly detection (Isolation Forest)...")
        time.sleep(0.3)
        
        progress_bar.progress(75, text="💡 Extracting hidden patterns & insights...")
        time.sleep(0.2)
        
        progress_bar.progress(85, text="🧠 Training Predictive Models (Random Forest)...")
        results = guardian.safe_run("full_analysis", run_full_analysis, df, target_col=target_val, is_automotive_data=is_auto)
        
        progress_bar.progress(100, text="✅ Analysis complete!")
        time.sleep(0.5)
        progress_bar.empty()
        
        if isinstance(results, dict) and results.get("_guardian_error"):
            st.error(f"⚠️ **Full analysis failed**: {results['message']}. Check `crash_dump/` folder for details.")
        else:
            # Check individual steps inside results for guardian errors
            for step_name in ['summary', 'correlations', 'anomalies', 'insights', 'data_quality']:
                step_result = results.get(step_name)
                if isinstance(step_result, dict) and step_result.get("_guardian_error"):
                    st.error(f"⚠️ **{step_name}** failed: {step_result['message']} (crash dump saved)")
            st.success("✅ **Breeze AI analysis complete!** (Protected by CacheGuardian)")
            st.session_state.breeze_results = results

    # Display Results
    if 'breeze_results' in st.session_state:
        results = st.session_state.breeze_results
        st.markdown("---")
        
        # ── Executive Verdict ──
        if results.get('verdict'):
            verdict = results['verdict']
            st.markdown("## 🎯 Executive Verdict")
            if verdict['status'] == 'success':
                st.info("**Executive Verdict:**")
                for line in verdict['narrative']:
                    st.markdown(line)
                
                # Show Feature Importance Chart
                if verdict['importances']:
                    tc = _get_theme_colors()
                    imp_df = pd.DataFrame(verdict['importances'])
                    fig = px.bar(imp_df, x='importance', y='feature', orientation='h', 
                                 title="Feature Importance (Random Forest)", color_discrete_sequence=[tc['primary']])
                    fig.update_layout(yaxis={'categoryorder':'total ascending'})
                    from utils.chart_builder import _apply_theme
                    st.plotly_chart(_apply_theme(fig, height=350), use_container_width=True)
            else:
                st.error(f"⚠️ **Prediction Engine Failed**: {verdict['message']}")
            st.markdown("---")

        # ── Data Quality Score ──
        quality = results['data_quality']
        st.markdown("## 📊 Data Quality Score")
        qc_cols = st.columns(5)
        score_color = t['accent_success'] if quality['overall'] >= 80 else t['accent_primary'] if quality['overall'] >= 60 else t['accent_danger']
        qc_cols[0].markdown(f"""
        <div class="metric-card" style="border-color: {score_color};">
            <div class="metric-value" style="color: {score_color}; font-size: 2.5rem;">{quality['overall']:.0f}%</div>
            <div class="metric-label">Overall Quality</div>
        </div>
        """, unsafe_allow_html=True)
        qc_cols[1].metric("Completeness", f"{quality['completeness']:.0f}%")
        qc_cols[2].metric("Uniqueness", f"{quality['uniqueness']:.0f}%")
        qc_cols[3].metric("Consistency", f"{quality['consistency']:.0f}%")
        qc_cols[4].metric("Validity", f"{quality['validity']:.0f}%")
        st.markdown("---")
        
        # ── AI Executive Briefing (Token-Efficient) ──
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.5rem;">
            <div style="font-size: 1.8rem;">✨</div>
            <div>
                <div style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; font-weight: 700;
                            color: {t['text_primary']};">AI Executive Briefing</div>
                <div style="font-size: 0.8rem; color: {t['text_secondary']};">
                    All stats computed locally. A short summary is sent to <strong>AI</strong> for a professional briefing.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        briefing_btn = st.button("✨ Generate AI Executive Briefing", use_container_width=True, key="briefing_btn")

        if briefing_btn:
            condensed = _condense_results_for_llm(results)
            if not condensed:
                st.warning("No analysis results available to summarize.")
            else:
                # Show what's actually being sent to the LLM
                with st.expander("🔍 Data sent to AI (tiny context)", expanded=False):
                    st.code(condensed, language="text")
                    st.caption(f"~{len(condensed.split())} words sent (vs hundreds for full schema)")

                with st.spinner("Generating executive briefing..."):
                    briefing = _call_briefing_api(condensed)

                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, {t['bg_glass']}, {t.get('bg_card', t['bg_glass'])});
                                border: 1px solid {t['accent_primary']}40; border-radius: 14px;
                                padding: 1.2rem 1.5rem; margin: 0.8rem 0;
                                box-shadow: 0 2px 12px {t['accent_primary']}15;">
                        <div style="font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em;
                                    color: {t['accent_primary']}; font-weight: 700; margin-bottom: 0.6rem;">
                            ✨ AI Executive Briefing
                        </div>
                        <div style="color: {t['text_primary']}; font-size: 0.95rem; line-height: 1.6;">
                            {briefing}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("---")
        
        # ── Core Analysis Tabs ──
        t_sum, t_corr, t_anom, t_ins, t_chart = st.tabs(["📋 Summary", "🔗 Correlations", "🔬 Anomalies", "💡 Insights", "📈 Auto-Charts"])
        
        with t_sum:
            for line in results['summary']:
                st.markdown(line)
                
        with t_corr:
            for line in results['correlations']['narrative']:
                st.markdown(line)
            if results['correlations']['matrix'] is not None:
                fig = create_correlation_heatmap(df, title="Correlation Matrix")
                if fig: st.plotly_chart(fig, use_container_width=True)
                
        with t_anom:
            for line in results['anomalies']['narrative']:
                st.markdown(line)
            if results['anomalies']['details']:
                det_df = pd.DataFrame(results['anomalies']['details'])
                det_df.columns = ['Column', 'Outliers', '% of Data', 'Min Outlier', 'Max Outlier', 'Column Mean', 'Column Std']
                st.dataframe(det_df, use_container_width=True, hide_index=True)
                
        with t_ins:
            if not results['insights']:
                st.success("No significant issues detected!")
            else:
                for insight in results['insights']:
                    severity_class = 'warning' if insight['severity'] == 'warning' else 'info'
                    st.markdown(f"""
                    <div class="insight-card {severity_class}">
                        <strong>{insight['icon']} {insight['title']}</strong><br>
                        <span style="color: {t['text_secondary']};">{insight['detail']}</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
        with t_chart:
            for i, suggestion in enumerate(results['chart_suggestions'][:4]):
                st.markdown(f"**{suggestion['title']}** - {suggestion['why']}")
                config = suggestion['config']
                chart_type = config.get('type', 'bar')
                x = config.get('x')
                y = config.get('y')
                if chart_type == 'heatmap':
                    fig = create_correlation_heatmap(df, title=suggestion['title'])
                else:
                    fig = create_chart(df, chart_type, x, y, title=suggestion['title'])
                if fig: st.plotly_chart(fig, use_container_width=True, key=f"auto_chart_{i}")
                st.markdown("---")

# ══════════════════════════════════════════════════════
# TAB 2: OMNI-CHART BUILDER
# ══════════════════════════════════════════════════════
with tab_omni:
    @st.fragment
    def render_omni_chart():
        st.markdown(f"""
        <div class="hero-section" style="padding: 1.5rem 2rem; margin-bottom: 2rem;">
            <div style="display: flex; align-items: center; gap: 1rem;">
                <div style="font-size: 3rem;">🎨</div>
                <div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: {t['text_primary']};">Omni-Chart Builder</div>
                    <div style="font-size: 0.9rem; color: {t['text_secondary']};">
                        Create any visualization imaginable without writing a single line of code. 
                        Supports Bar, Line, Scatter, 3D Scatter, Area, Pie, Heatmaps, Box, and Violin plots.
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        chart_types = ['Bar', 'Line', 'Scatter', 'Scatter 3D', 'Area', 'Pie', 'Donut', 'Histogram', 'Box', 'Violin', 'Density Heatmap']

        c1, c2, c3 = st.columns(3)
        with c1:
            sel_type = st.selectbox("📊 Chart Type", chart_types)
            sel_x = st.selectbox("👉 X-Axis (Required)", df.columns)
        with c2:
            sel_y = st.selectbox("👆 Y-Axis (Optional)", ['-- None --'] + list(df.columns))
            sel_color = st.selectbox("🎨 Color Grouping (Optional)", ['-- None --'] + list(df.columns))
        with c3:
            sel_size = st.selectbox("📏 Size Variable (For Scatters/3D)", ['-- None --'] + list(df.columns))
            sel_facet = st.selectbox("🪟 Facet / Split (For 3D Z-Axis)", ['-- None --'] + list(df.columns))

        c4, c5 = st.columns([1, 2])
        with c4:
            sel_agg = st.selectbox("∑ Aggregation (If Y is numeric)", ['Mean', 'Sum', 'Count', 'Min', 'Max', 'Median', '-- Raw Data --'])

        y_col = sel_y if sel_y != '-- None --' else None
        color_col = sel_color if sel_color != '-- None --' else None
        size_col = sel_size if sel_size != '-- None --' else None
        facet_col = sel_facet if sel_facet != '-- None --' else None
        agg = sel_agg if sel_agg != '-- Raw Data --' else None

        st.markdown("---")

        with st.spinner("Generating Omni-Chart..."):
            try:
                fig = build_omni_chart(df, sel_type, sel_x, y_col, color_col, size_col, facet_col, agg=agg, height=600)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to generate chart. Please adjust your axis selections. (Error: {e})")
                if sel_type == 'Scatter 3D' and not (y_col and (size_col or facet_col or color_col)):
                    st.info("💡 **Hint for 3D Scatter**: You need an X, Y, and a 3rd numeric column selected in either Size, Color, or Facet.")

    render_omni_chart()

# ══════════════════════════════════════════════════════
# CacheGuardian Diagnostics Panel
# ══════════════════════════════════════════════════════
st.markdown("---")
with st.expander("🛡️ **CacheGuardian Diagnostics** — Cache Engine & Crash Recovery", expanded=False):
    stats = guardian.get_cache_stats()
    
    diag_cols = st.columns(5)
    diag_cols[0].metric("🔧 Engine", stats["engine"].split()[0])
    diag_cols[1].metric("📦 Cache Entries", stats["entries"])
    diag_cols[2].metric("💾 Cache Size", f"{stats['total_size_mb']} MB")
    diag_cols[3].metric("🧠 Memory", f"{stats['memory_mb']} MB")
    diag_cols[4].metric("💥 Crash Dumps", stats["crash_dumps"])
    
    col_clear, col_info = st.columns(2)
    with col_clear:
        if st.button("🗑️ Clear Analysis Cache", use_container_width=True):
            cleared = guardian.clear_cache()
            st.success(f"✅ Cleared {cleared} cached analysis files.")
    with col_info:
        st.markdown(f"""
        <div class="why-badge">
            <strong>💡 How it works:</strong> CacheGuardian wraps every heavy analysis in crash protection. 
            If an operation fails (memory error, data issue), it saves a crash dump to <code>crash_dump/</code> 
            and recovers gracefully instead of crashing the app.
        </div>
        """, unsafe_allow_html=True)
    
    # Show crash reports if any
    reports = guardian.get_crash_reports()
    if reports:
        st.markdown("#### 💥 Recent Crash Dumps")
        for report in reports[:5]:
            with st.expander(f"📄 {report['filename']} ({report['size_kb']} KB)"):
                st.code(report['content'], language="text")

