"""
🚗 Vehicle Analytics — Specialized automotive analysis engines with auto-column detection.
"""

import streamlit as st
import pandas as pd
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.automotive import (
    get_available_analyses, ANALYSIS_CATALOG, ANALYSIS_RUNNERS,
    detect_columns, parse_ai_commands,
)
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand
from utils.session_manager import track_change

st.set_page_config(page_title="Vehicle Analytics — AutoAnalytics Pro", page_icon="🚗", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("racing", t["accent_primary"])} Vehicle Analytics', unsafe_allow_html=True)
st.markdown("*Automotive-specific analysis engines that auto-detect relevant columns. One-click to run any analysis.*")

# ── Check for data ──
if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload or load a sample dataset.")
    st.stop()

df = st.session_state.df

if 'custom_mapping' not in st.session_state:
    st.session_state.custom_mapping = {}

st.markdown("---")

# ══════════════════════════════════════════════════════
# Auto-Detection Summary
# ══════════════════════════════════════════════════════

detected = detect_columns(df)

st.markdown("### 📡 Auto-Detected Automotive Columns")

if detected:
    det_data = [{'Field': k.replace('_', ' ').title(), 'Mapped Column': v} for k, v in detected.items()]
    
    col_det1, col_det2 = st.columns([2, 1])
    with col_det1:
        st.dataframe(pd.DataFrame(det_data), use_container_width=True, hide_index=True)
    with col_det2:
        st.metric("Auto-Detected", f"{len(detected)} / {len(df.columns)}")
        st.markdown(f"""
        <div class="why-badge">
            <strong>{icon("lightbulb", "#FBBF24", 16)} How it works:</strong> We match your column names against known automotive field patterns 
            (e.g., "Battery_Health_Pct" → Battery Health, "CO2_Emissions" → Emissions).
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("No automotive columns auto-detected. Use the **AI Smart Command** below to map them manually with simple text commands.")

st.markdown("---")

# ══════════════════════════════════════════════════════
# 🤖 AI Smart Command — Natural Language Column Mapping
# ══════════════════════════════════════════════════════

st.markdown(f"""
<div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.5rem;">
    <div>{icon("brain", t['accent_primary'], 28)}</div>
    <div>
        <div style="font-family: 'Outfit', sans-serif; font-size: 1.4rem; font-weight: 700;
                    color: {t['text_primary']};">AI Smart Command</div>
        <div style="font-size: 0.85rem; color: {t['text_secondary']};">
            Type simple commands to map columns and run analyses — no dropdowns needed.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Example commands
st.markdown(f"""
<div style="background: {t['bg_glass']}; border: 1px solid {t['border_subtle']};
            border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 1rem;">
    <div style="font-size: 0.8rem; color: {t['text_secondary']}; text-transform: uppercase;
                letter-spacing: 0.08em; margin-bottom: 0.5rem; font-weight: 600;">
        Example Commands
    </div>
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.4rem 2rem; font-size: 0.85rem;">
        <div><code style="color: {t['accent_primary']};">battery = Battery_Health_Pct</code> <span style="color: {t['text_muted']};">— map field to column</span></div>
        <div><code style="color: {t['accent_primary']};">range = kwh</code> <span style="color: {t['text_muted']};">— fuzzy match column</span></div>
        <div><code style="color: {t['accent_primary']};">analyze battery</code> <span style="color: {t['text_muted']};">— run battery analysis</span></div>
        <div><code style="color: {t['accent_primary']};">fuel = mpg; run fuel</code> <span style="color: {t['text_muted']};">— map + run in one go</span></div>
        <div><code style="color: {t['accent_primary']};">speed = velocity</code> <span style="color: {t['text_muted']};">— AI finds best match</span></div>
        <div><code style="color: {t['accent_primary']};">emissions</code> <span style="color: {t['text_muted']};">— just type analysis name</span></div>
    </div>
</div>
""", unsafe_allow_html=True)

col_cmd, col_btn = st.columns([4, 1])

with col_cmd:
    ai_command = st.text_area(
        "Type your commands here",
        placeholder="e.g.  battery = Battery_Health_Pct\nrange = kwh\nanalyze battery",
        height=100,
        key="ai_command_input",
        label_visibility="collapsed",
    )

with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    ai_run = st.button("🤖 Run AI Command", use_container_width=True, type="primary", key="ai_cmd_btn")

# Process AI commands
if ai_run and ai_command.strip():
    result = parse_ai_commands(ai_command, df)
    
    # Show AI log
    if result['log']:
        st.markdown(f"""
        <div style="background: {t['bg_glass']}; border: 1px solid {t['border_subtle']};
                    border-radius: 12px; padding: 1rem 1.2rem; margin-top: 0.5rem;">
            <div style="font-size: 0.8rem; color: {t['text_secondary']}; text-transform: uppercase;
                        letter-spacing: 0.08em; margin-bottom: 0.5rem; font-weight: 600;">
                {icon("lightning", t['accent_primary'], 14)} AI Results
            </div>
        </div>
        """, unsafe_allow_html=True)
        for msg in result['log']:
            st.markdown(f"&nbsp;&nbsp;{msg}")
    
    # Apply mappings to session state
    if result['mapping']:
        st.session_state.custom_mapping.update(result['mapping'])
    
    # Auto-run analysis if requested
    if result['analysis']:
        analysis_key = result['analysis']
        available, current_mapping = get_available_analyses(df, st.session_state.custom_mapping)
        
        # Find the matching analysis
        target = None
        for a in available:
            if a['key'] == analysis_key:
                target = a
                break
        
        if target:
            runner = ANALYSIS_RUNNERS.get(analysis_key)
            if runner:
                st.markdown(f"## {target['name']}")
                with st.spinner(f"Running {target['name']}..."):
                    cols = {**target['required_cols'], **target['optional_cols']}
                    results = runner(df, cols)
                
                if results.get('insights'):
                    st.markdown("##### 💡 Key Insights")
                    for insight in results['insights']:
                        st.markdown(f"""
                        <div class="insight-card">{insight}</div>
                        """, unsafe_allow_html=True)
                
                if results.get('charts'):
                    st.markdown("##### 📈 Visualizations")
                    chart_cols = st.columns(2)
                    for i, fig in enumerate(results['charts']):
                        with chart_cols[i % 2]:
                            st.plotly_chart(fig, use_container_width=True, key=f"ai_chart_{analysis_key}_{i}")
        else:
            config = ANALYSIS_CATALOG.get(analysis_key, {})
            st.warning(f"Cannot run **{config.get('name', analysis_key)}** — required columns are still missing. "
                       f"Please map: `{'`, `'.join(config.get('required', []))}`")
    
    elif not result['mapping']:
        pass  # No action needed, log messages already shown

st.markdown("---")

# ══════════════════════════════════════════════════════
# Manual Column Mapping (Dropdown Fallback)
# ══════════════════════════════════════════════════════

st.markdown("### 🎛️ Manual Column Mapping")
st.markdown("Fine-tune column mappings with dropdowns, or use the AI command above for faster setup.")

with st.expander("Configure Manual Column Mapping"):
    all_fields = set()
    for config in ANALYSIS_CATALOG.values():
        all_fields.update(config['required'])
        all_fields.update(config['optional'])
        
    all_fields = sorted(list(all_fields))
    col_options = ["None"] + df.columns.tolist()
    
    col1, col2, col3 = st.columns(3)
    
    mapping_changed = False
    
    for i, field in enumerate(all_fields):
        # Determine current selection
        current_val = st.session_state.custom_mapping.get(field, detected.get(field))
        index = col_options.index(current_val) if current_val in col_options else 0
        
        with [col1, col2, col3][i % 3]:
            selected_col = st.selectbox(
                field.replace('_', ' ').title(),
                options=col_options,
                index=index,
                key=f"map_{field}"
            )
            
            if selected_col != "None":
                if st.session_state.custom_mapping.get(field) != selected_col:
                    st.session_state.custom_mapping[field] = selected_col
                    mapping_changed = True
            elif field in st.session_state.custom_mapping:
                del st.session_state.custom_mapping[field]
                mapping_changed = True

    if mapping_changed:
        track_change()
        st.rerun()

st.markdown("---")

# ══════════════════════════════════════════════════════
# Available Analyses — isolated fragment
# ══════════════════════════════════════════════════════

@st.fragment
def render_analyses():
    available_analyses, current_mapping = get_available_analyses(df, st.session_state.custom_mapping)

    st.markdown("### 🚀 Available One-Click Analyses")

    if not available_analyses:
        st.warning("No automotive analyses are available for this dataset. Use the **AI Smart Command** or **Manual Column Mapping** above to assign required columns.")

        st.markdown("#### 📋 Required Columns for Each Analysis")
        for key, config in ANALYSIS_CATALOG.items():
            with st.expander(f"{config['name']}"):
                st.markdown(f"**Why use this:** {config['why']}")
                st.markdown(f"**Required columns:** `{'`, `'.join(config['required'])}`")
                st.markdown(f"**Optional columns:** `{'`, `'.join(config['optional'])}`")
        return

    for analysis in available_analyses:
        key = analysis['key']

        with st.container():
            col_info, col_btn = st.columns([4, 1])

            with col_info:
                st.markdown(f"#### {analysis['name']}")

                st.markdown(f"""
                <div class="why-badge">
                    <strong>{icon("lightbulb", "#FBBF24", 16)} Why use this:</strong> {analysis['why']}
                </div>
                """, unsafe_allow_html=True)

                all_mapped = {**analysis['required_cols'], **analysis['optional_cols']}
                mapped_str = ", ".join([f"`{k}`→{v}" for k, v in all_mapped.items()])
                st.caption(f"📎 Mapped columns: {mapped_str}")

                comp_pct = int(analysis['completeness'] * 100)
                st.progress(analysis['completeness'], text=f"Data completeness: {comp_pct}%")

            with col_btn:
                st.markdown("<br><br>", unsafe_allow_html=True)
                run_clicked = st.button(
                    "🚀 Run Analysis",
                    key=f"run_{key}",
                    use_container_width=True,
                    type="primary"
                )

            if run_clicked:
                runner = ANALYSIS_RUNNERS.get(key)
                if runner:
                    with st.spinner(f"Running {analysis['name']}..."):
                        cols = {**analysis['required_cols'], **analysis['optional_cols']}
                        results = runner(df, cols)

                    if results.get('insights'):
                        st.markdown("##### 💡 Key Insights")
                        for insight in results['insights']:
                            st.markdown(f"""
                            <div class="insight-card">
                                {insight}
                            </div>
                            """, unsafe_allow_html=True)

                    if results.get('charts'):
                        st.markdown("##### 📈 Visualizations")
                        chart_cols = st.columns(2)
                        for i, fig in enumerate(results['charts']):
                            with chart_cols[i % 2]:
                                st.plotly_chart(fig, use_container_width=True, key=f"auto_chart_{key}_{i}")

            st.markdown("---")

render_analyses()

# ══════════════════════════════════════════════════════
# Run All Analyses
# ══════════════════════════════════════════════════════

st.markdown("### 🎯 Run All Available Analyses")
st.markdown(f"""
<div class="why-badge">
    <strong>{icon("lightbulb", "#FBBF24", 16)} Why:</strong> Get a comprehensive automotive health check of your entire dataset in one click.
    All available analyses will run sequentially and display their findings.
</div>
""", unsafe_allow_html=True)

if st.button("🚀 RUN ALL ANALYSES", use_container_width=True, type="primary"):
    available_analyses, _ = get_available_analyses(df, st.session_state.custom_mapping)
    for analysis in available_analyses:
        key = analysis['key']
        runner = ANALYSIS_RUNNERS.get(key)
        
        if runner:
            st.markdown(f"## {analysis['name']}")
            
            with st.spinner(f"Running {analysis['name']}..."):
                cols = {**analysis['required_cols'], **analysis['optional_cols']}
                results = runner(df, cols)
            
            # Insights
            if results.get('insights'):
                for insight in results['insights']:
                    st.markdown(f"""
                    <div class="insight-card">{insight}</div>
                    """, unsafe_allow_html=True)
            
            # Charts in grid
            if results.get('charts'):
                chart_cols = st.columns(2)
                for i, fig in enumerate(results['charts']):
                    with chart_cols[i % 2]:
                        st.plotly_chart(fig, use_container_width=True, key=f"all_chart_{key}_{i}")
            
            st.markdown("---")
    
    st.success("✅ All analyses complete!")
