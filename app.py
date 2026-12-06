"""
🚗 Automotive Data Analysis Toolkit
Main entry point — Landing page, global state management, and data loader.
"""

import streamlit as st
import pandas as pd
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import load_uploaded_file, load_uploaded_file_chunked, SAMPLE_DATASETS, get_column_info
from utils.automotive import detect_columns
from utils import chunk_engine
from utils.feather_cache import clear_cache, get_cache_info
from utils.duckdb_engine import (
    compute_home_kpis_duckdb,
    csv_to_parquet_if_missing,
    get_duckdb_connection,
    register_table,
)
from utils.ask_data_copilot import render_copilot_tab
from utils.theme_manager import (
    apply_theme, render_sidebar_brand,
    get_current_theme, icon, icon_text, icon_badge, ICONS
)
from utils.session_manager import (
    save_project_to_disk, load_project_from_disk, export_project_bytes,
    load_project_from_bytes, list_saved_projects, delete_saved_project,
    get_last_saved_session, auto_save_snapshot, track_change, is_dirty, clear_dirty,
    is_cloud_env,
)

# ── Page Configuration ──
st.set_page_config(
    page_title="AutoAnalytics Pro — Automotive Data Toolkit",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Apply Theme ──
apply_theme()

# ── Session State & Cache Initialization ──

@st.cache_resource(show_spinner=False)
def _warmup_startup_resources() -> bool:
    """Initialize shared DuckDB engine and pre-convert local startup CSVs to Parquet."""
    get_duckdb_connection()
    sample_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_automotive_data.csv")
    if os.path.exists(sample_csv):
        csv_to_parquet_if_missing(sample_csv, dataset_name="test_automotive_data.csv")
    return True


_warmup_startup_resources()


def _reset_session_dataset() -> None:
    """Clear per-user dataset state strictly inside st.session_state."""
    st.session_state.df = None
    st.session_state.original_df = None
    st.session_state.dataset_name = None
    st.session_state.parquet_path = None
    st.session_state.dataset_hash = None
    st.session_state.cleaning_applied = False
    st.session_state.is_automotive_data = False
    st.session_state.chunk_mode = False
    st.session_state.chunk_metadata = None
    st.session_state.pending_large_file = None
    st.session_state._sidebar_stats = None
    st.session_state._is_dirty = False
    st.session_state.pop("copilot_history_home", None)


_DEFAULT_SESSION_KEYS = {
    "df": None,
    "dataset_name": None,
    "original_df": None,
    "parquet_path": None,
    "dataset_hash": None,
    "cleaning_applied": False,
    "is_automotive_data": False,
    "chunk_mode": False,
    "chunk_metadata": None,
    "pending_large_file": None,
    "_is_dirty": False,
}
for _k, _v in _DEFAULT_SESSION_KEYS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════════════
# EXIT CONFIRMATION DIALOG (st.dialog)
# ══════════════════════════════════════════════════════

@st.dialog("Save your progress?", width="small")
def exit_confirmation_dialog():
    """Modal dialog shown when user clicks Exit / Close Project."""
    t = get_current_theme()
    st.markdown(f"""
    <div style="text-align:center; padding: 0.5rem 0 1rem;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">💾</div>
        <div style="font-size: 1.1rem; font-weight: 700; color: {t['text_primary']};
                    margin-bottom: 0.5rem;">Save Before Exiting?</div>
        <div style="font-size: 0.85rem; color: {t['text_secondary']}; line-height: 1.6;">
            You have unsaved changes to <strong>{st.session_state.get('dataset_name', 'your project')}</strong>.
            Would you like to save your progress before closing?
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_yes, col_no, col_cancel = st.columns(3)
    with col_yes:
        if st.button("✅ Yes, Save", use_container_width=True, type="primary", key="exit_save_yes"):
            project_name = st.session_state.get('dataset_name', 'project') or 'project'
            success, result = save_project_to_disk(project_name)
            if not success:
                st.error(f"❌ Save failed: {result}")
                return
            _reset_session_dataset()
            st.rerun()
    with col_no:
        if st.button("🚫 No, Exit", use_container_width=True, type="secondary", key="exit_save_no"):
            _reset_session_dataset()
            st.rerun()
    with col_cancel:
        if st.button("↩️ Cancel", use_container_width=True, type="secondary", key="exit_save_cancel"):
            st.rerun()


# ══════════════════════════════════════════════════════
# SIDEBAR — Data Loading
# ══════════════════════════════════════════════════════

with st.sidebar:
    # Premium branding
    render_sidebar_brand()
    
    st.markdown("---")
    

    
    t = get_current_theme()
    
    # ── File Upload ──
    st.markdown(f'##### {icon("upload", "#60A5FA", 18)} Load Your Data', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload CSV, JSON, or Excel",
        type=['csv', 'json', 'xlsx', 'xls'],
        help="Drop your automotive dataset here — we'll auto-detect columns and prepare analysis tools.",
        label_visibility="collapsed",
    )
    
    if not uploaded_file:
        st.session_state._last_uploaded_sig = None

    if uploaded_file:
        upload_sig = (uploaded_file.name, getattr(uploaded_file, "size", None))
        # Read raw bytes once for size detection
        raw_bytes = uploaded_file.read()
        uploaded_file.seek(0)  # reset for potential re-read

        if chunk_engine.is_large_file(raw_bytes):
            # ── Large File Detected — Show Choice UI ──
            file_size_mb = chunk_engine.get_file_size_mb(raw_bytes)
            est_ram_mb = chunk_engine.estimate_memory_mb(raw_bytes)

            st.markdown(f"""
            <div style="background: rgba(17, 24, 39, 0.6);
                        backdrop-filter: blur(12px);
                        border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 14px;
                        padding: 1.2rem; margin: 0.5rem 0;">
                <div style="text-align:center; font-size:1rem; font-weight:700; color:#60A5FA; margin-bottom:0.8rem;">
                    {icon("package", "#60A5FA", 20)} Large Dataset Detected
                </div>
                <div style="text-align:center; font-size:0.8rem; color:#94A3B8; margin-bottom:1rem;">
                    {file_size_mb/1024:.1f} GB  •  ~{est_ram_mb/1024:.1f} GB RAM required
                </div>
                <div style="background:#0B1120; border-radius:8px; padding:0.8rem; margin-bottom:0.6rem;">
                    <div style="color:#10B981; font-weight:600; font-size:0.85rem;">
                        {icon("lightning", "#10B981", 16)} Chunk Mode <span style="color:#94A3B8; font-weight:400;">(Recommended)</span>
                    </div>
                    <div style="color:#94A3B8; font-size:0.75rem; margin-top:0.3rem;">
                        Loads a smart 200K-row sample in ~15 seconds.<br>
                        All analytics work instantly. Zero crash risk.
                    </div>
                </div>
                <div style="background:#0B1120; border-radius:8px; padding:0.8rem;">
                    <div style="color:#FB923C; font-weight:600; font-size:0.85rem;">
                        {icon("turtle", "#FB923C", 16)} Traditional Mode
                    </div>
                    <div style="color:#94A3B8; font-size:0.75rem; margin-top:0.3rem;">
                        Loads the entire dataset. May take 2-4 minutes.<br>
                        Higher memory usage. Risk of slowdown.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                chunk_btn = st.button("⚡ Load Chunked", use_container_width=True, type="primary", key="btn_chunk_load")
            with btn_col2:
                full_btn = st.button("🐢 Load Full", use_container_width=True, type="secondary", key="btn_full_load")

            if chunk_btn or full_btn:
                mode = 'chunk' if chunk_btn else 'full'
                mode_label = "Chunk Mode" if chunk_btn else "Traditional Mode"
                with st.spinner(f"Loading in {mode_label}..."):
                    df, metadata = load_uploaded_file_chunked(raw_bytes, uploaded_file.name, mode=mode)
                if df is not None:
                    parquet_path, d_hash = register_table(df, table_name='dataset', dataset_name=uploaded_file.name)
                    st.session_state.df = df
                    st.session_state.parquet_path = parquet_path
                    st.session_state.dataset_hash = d_hash
                    # Lazy copy: don't duplicate the DataFrame until cleaning is applied
                    st.session_state.original_df = None
                    st.session_state.raw_bytes = raw_bytes
                    st.session_state.dataset_name = uploaded_file.name
                    st.session_state.cleaning_applied = False
                    st.session_state.chunk_mode = (mode == 'chunk')
                    st.session_state.chunk_metadata = metadata
                    st.session_state._sidebar_stats = None  # invalidate cached stats
                    st.session_state._last_uploaded_sig = upload_sig
                    st.session_state.pop("copilot_history_home", None)
                    detected = detect_columns(df)
                    st.session_state.is_automotive_data = len(detected) > 0
                    track_change()
                    st.rerun()
        elif st.session_state.get("_last_uploaded_sig") != upload_sig:
            # ── Small File — Load once per new upload ──
            df, raw_bytes = load_uploaded_file(uploaded_file)
            if df is not None:
                parquet_path, d_hash = register_table(df, table_name='dataset', dataset_name=uploaded_file.name)
                st.session_state.df = df
                st.session_state.parquet_path = parquet_path
                st.session_state.dataset_hash = d_hash
                # Lazy copy: don't duplicate the DataFrame until cleaning is applied
                st.session_state.original_df = None
                st.session_state.raw_bytes = raw_bytes
                st.session_state.dataset_name = uploaded_file.name
                st.session_state.cleaning_applied = False
                st.session_state.chunk_mode = False
                st.session_state.chunk_metadata = None
                st.session_state._sidebar_stats = None  # invalidate cached stats
                st.session_state._last_uploaded_sig = upload_sig
                st.session_state.pop("copilot_history_home", None)
                detected = detect_columns(df)
                st.session_state.is_automotive_data = len(detected) > 0
                track_change()

                st.success(f"✅ Loaded: {uploaded_file.name}")

                if len(df.columns) == 1:
                    st.error("🚨 **Structural Issue Detected:** All data is crammed into a single column. Please use the **Smart Data Fixer** page to resolve this.")
    
    st.markdown("---")
    
    # ── Sample Datasets ──
    st.markdown(f'##### {icon("flask", "#8B5CF6", 18)} Or Try a Sample Dataset', unsafe_allow_html=True)
    
    for name, info in SAMPLE_DATASETS.items():
        col1, col2 = st.columns([3, 1])
        with col1:
            st.caption(info['description'][:80] + '...')
        with col2:
            if st.button("Load", key=f"load_{name}", use_container_width=True):
                with st.spinner(f"Generating {name}..."):
                    df = info['generator']()
                    parquet_path, d_hash = register_table(df, table_name='dataset', dataset_name=name)
                    st.session_state.df = df
                    st.session_state.parquet_path = parquet_path
                    st.session_state.dataset_hash = d_hash
                    # Lazy copy: don't duplicate the DataFrame until cleaning is applied
                    st.session_state.original_df = None
                    st.session_state.dataset_name = name
                    st.session_state.cleaning_applied = False
                    st.session_state.chunk_mode = False
                    st.session_state.chunk_metadata = None
                    st.session_state._sidebar_stats = None  # invalidate cached stats
                    st.session_state.pop("copilot_history_home", None)
                    detected = detect_columns(df)
                    st.session_state.is_automotive_data = len(detected) > 0
                    track_change()
                    st.rerun()
    
    # ── Active Dataset Info ──
    if st.session_state.df is not None:
        st.markdown("---")
        st.markdown(f'##### {icon("clipboard", "#60A5FA", 18)} Active Dataset', unsafe_allow_html=True)
        df = st.session_state.df
        st.markdown(f"**{st.session_state.dataset_name}**")

        # ── Cache sidebar stats to avoid recomputing on every rerun ──
        if st.session_state.get('_sidebar_stats') is None:
            st.session_state._sidebar_stats = {
                'missing': int(df.isna().sum().sum()),
                'duplicates': int(df.duplicated().sum()),
            }
        _stats = st.session_state._sidebar_stats

        # ── Chunk Mode Banner ──
        if st.session_state.chunk_mode and st.session_state.chunk_metadata:
            meta = st.session_state.chunk_metadata
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(16, 185, 129, 0.05));
                        border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px;
                        padding: 0.6rem 0.8rem; margin-bottom: 0.7rem;
                        font-size: 0.78rem; color: #A7F3D0;">
                {icon("package", "#10B981", 14)} <strong>Chunk Mode</strong>: Analyzing
                <strong>{meta['sample_rows']:,}</strong> of
                <strong>{meta['total_rows']:,}</strong> rows
                <span style="color:#6EE7B7;">({meta['file_size_mb']:.1f} MB file)</span>
            </div>
            """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", f"{len(df.columns)}")
        
        c3, c4 = st.columns(2)
        c3.metric("Missing", f"{_stats['missing']:,}")
        c4.metric("Duplicates", f"{_stats['duplicates']:,}")
        
        if st.button(f"🗑️ Clear Dataset", use_container_width=True, type="secondary"):
            _reset_session_dataset()
            st.rerun()

    # ── Project & Session Controls ──
    if st.session_state.df is not None:
        st.markdown("---")
        st.markdown(f'##### {icon("save", "#10B981", 18)} Project & Session', unsafe_allow_html=True)

        # Save status badge
        if is_dirty():
            st.markdown("""
            <div style="background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.3);
                        border-radius: 8px; padding: 0.4rem 0.8rem; font-size: 0.78rem;
                        color: #FBBF24; text-align: center; margin-bottom: 0.6rem;">
                🟡 Unsaved Changes
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.3);
                        border-radius: 8px; padding: 0.4rem 0.8rem; font-size: 0.78rem;
                        color: #10B981; text-align: center; margin-bottom: 0.6rem;">
                🟢 All Saved
            </div>
            """, unsafe_allow_html=True)

        # Quick Save to local disk (hidden on cloud — filesystem is ephemeral)
        if not is_cloud_env():
            if st.button(f"💾 Save Project", use_container_width=True, type="primary", key="sidebar_save_proj"):
                project_name = st.session_state.get('dataset_name', 'project') or 'project'
                success, result = save_project_to_disk(project_name)
                if success:
                    st.success(f"✅ Saved: {project_name}")
                    st.rerun()
                else:
                    st.error(f"❌ Save failed: {result}")

        # Download .aaproj for portability
        project_name = st.session_state.get('dataset_name', 'project') or 'project'
        proj_bytes = export_project_bytes(project_name)
        if proj_bytes is not None:
            st.download_button(
                label="📥 Download .aaproj",
                data=proj_bytes,
                file_name=f"{project_name}.aaproj",
                mime="application/octet-stream",
                use_container_width=True,
                key="sidebar_download_proj",
            )
        else:
            st.warning("⚠️ Could not prepare download — data may be unsupported.")

        # Exit / Close Project
        if st.button(f"🚪 Close Project", use_container_width=True, type="secondary", key="sidebar_exit_proj"):
            if is_dirty():
                exit_confirmation_dialog()
            else:
                _reset_session_dataset()
                st.rerun()

    # ── Open Saved Project ──
    st.markdown("---")
    st.markdown(f'##### {icon("folder_open", "#F59E0B", 18)} Open Project', unsafe_allow_html=True)

    # Upload .aaproj file
    uploaded_proj = st.file_uploader(
        "Open .aaproj file",
        type=['aaproj'],
        help="Upload a previously saved AutoAnalytics project file to restore your session.",
        label_visibility="collapsed",
        key="sidebar_open_proj_uploader",
    )
    if uploaded_proj:
        proj_bytes = uploaded_proj.read()
        if load_project_from_bytes(proj_bytes):
            st.success(f"✅ Project restored: {st.session_state.get('dataset_name', 'Unknown')}")
            st.rerun()
        else:
            st.error("❌ Failed to load project file. It may be corrupted.")

    # Auto-save hidden trigger (for JS visibility-change hook) — local only
    if st.session_state.df is not None and not is_cloud_env():
        _auto_save_placeholder = st.empty()
        if _auto_save_placeholder.button("auto-save", key="auto-save-trigger",
                                          type="secondary", use_container_width=True):
            auto_save_snapshot()
        # Hide the auto-save button with CSS
        st.markdown("""
        <style>
        button[kind="secondary"][data-testid="stBaseButton-secondary"]:has(p:contains("auto-save")) {
            display: none !important;
        }
        /* Fallback: hide by key attribute */
        [data-testid="stBaseButton-secondary"][id*="auto-save-trigger"] {
            display: none !important;
        }
        </style>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# MAIN — Landing Page
# ══════════════════════════════════════════════════════

t = get_current_theme()

# Hero Section — Matching HTML reference design
st.markdown(f"""
<div class="hero-section">
    <div class="hero-badge">
        {icon("sparkles", "#F59E0B", 14)} Powered by Breeze AI Intelligence
    </div>
    <div class="hero-title">
        The All-In-One<br>
        <span class="gradient-text">Automotive Data Platform</span>
    </div>
    <div class="hero-subtitle">
        Analyze any vehicle dataset effortlessly — from EV battery health to fleet emissions, 
        with one-click insights, smart cleaning, and predictive modeling.
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# RESUME LAST SESSION & SAVED PROJECTS HUB
# ══════════════════════════════════════════════════════

if st.session_state.df is None and not is_cloud_env():
    # Check for auto-saved session (local only — cloud filesystem is ephemeral)
    last_session = get_last_saved_session()
    saved_projects = list_saved_projects()

    if last_session or saved_projects:
        st.markdown(f'### {icon("history", "#A78BFA")} Pick Up Where You Left Off', unsafe_allow_html=True)

        # ── Resume Last Session Card ──
        if last_session:
            saved_time = last_session.get('saved_at', 'Unknown')
            try:
                from datetime import datetime as dt
                saved_dt = dt.fromisoformat(saved_time)
                time_ago = saved_dt.strftime('%b %d, %Y at %I:%M %p')
            except Exception:
                time_ago = saved_time

            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(167,139,250,0.10), rgba(59,130,246,0.08));
                        backdrop-filter: blur(16px);
                        border: 1px solid rgba(167,139,250,0.25); border-radius: 16px;
                        padding: 1.5rem; margin-bottom: 1.5rem;
                        box-shadow: 0 8px 32px rgba(0,0,0,0.2);">
                <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1rem;">
                    {icon("history", "#A78BFA", 28)}
                    <div>
                        <div style="font-size:1.1rem; font-weight:700; color:#F8FAFC;">⚡ Resume Last Session</div>
                        <div style="font-size:0.8rem; color:#94A3B8;">
                            {last_session.get('dataset_name', 'Unknown Dataset')} •
                            {last_session.get('rows', 0):,} rows × {last_session.get('columns', 0)} cols •
                            Saved {time_ago}
                        </div>
                    </div>
                </div>
                <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">
                    {'<span style="background:rgba(16,185,129,0.15); color:#10B981; padding:0.2rem 0.6rem; border-radius:6px; font-size:0.7rem;">✅ Data Cleaned</span>' if last_session.get('cleaning_applied') else ''}
                    {'<span style="background:rgba(59,130,246,0.15); color:#60A5FA; padding:0.2rem 0.6rem; border-radius:6px; font-size:0.7rem;">🚗 Automotive</span>' if last_session.get('is_automotive') else ''}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("⚡ Resume Progress", type="primary", use_container_width=True, key="resume_last_session"):
                from utils.session_manager import AUTOSAVE_FILE
                if load_project_from_disk(AUTOSAVE_FILE):
                    st.success("✅ Session restored successfully!")
                    st.rerun()
                else:
                    st.error("❌ Failed to restore session. The auto-save may be corrupted.")

        # ── Saved Projects List ──
        if saved_projects:
            st.markdown(f'#### {icon("folder_open", "#F59E0B", 20)} Saved Projects on Disk', unsafe_allow_html=True)

            for i, proj in enumerate(saved_projects[:6]):
                saved_time = proj.get('saved_at', 'Unknown')
                try:
                    from datetime import datetime as dt
                    saved_dt = dt.fromisoformat(saved_time)
                    time_display = saved_dt.strftime('%b %d, %Y %I:%M %p')
                except Exception:
                    time_display = saved_time

                with st.container():
                    pc1, pc2, pc3 = st.columns([4, 1, 1])
                    with pc1:
                        st.markdown(f"""
                        <div style="padding:0.4rem 0;">
                            <div style="font-weight:600; color:#F8FAFC; font-size:0.95rem;">
                                {icon("disk", "#60A5FA", 16)} {proj['name']}
                            </div>
                            <div style="font-size:0.75rem; color:#94A3B8;">
                                {proj.get('dataset_name', '')} • {proj.get('rows', 0):,} rows •
                                {proj.get('file_size_kb', 0):.0f} KB • {time_display}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    with pc2:
                        if st.button("📂 Open", key=f"open_proj_{i}", use_container_width=True):
                            if load_project_from_disk(proj['filepath']):
                                st.success(f"✅ Loaded: {proj['name']}")
                                st.rerun()
                            else:
                                st.error("❌ Failed to load project.")
                    with pc3:
                        if st.button("🗑️", key=f"del_proj_{i}", use_container_width=True):
                            delete_saved_project(proj['name'])
                            st.rerun()

            st.markdown("---")

# Quick Status
if st.session_state.df is not None:
    df = st.session_state.df
    if not st.session_state.get("parquet_path") or not st.session_state.get("dataset_hash"):
        _pq, _dh = register_table(
            df,
            table_name="dataset",
            dataset_name=st.session_state.get("dataset_name") or "dataset",
        )
        st.session_state.parquet_path = _pq
        st.session_state.dataset_hash = _dh

    # Status badges — matching HTML's "Data Active" + "Automotive Detected" badges
    badges_html = '<div style="display:flex; gap:0.5rem; margin-bottom:0.75rem; flex-wrap:wrap;">'
    badges_html += '<span class="status-badge status-badge-success">{} Data Active</span>'.format(icon("check_circle", "#10B981", 12))
    if st.session_state.is_automotive_data:
        badges_html += '<span class="status-badge status-badge-blue">{} Automotive Detected</span>'.format(icon("car", "#60A5FA", 12))
    badges_html += '<span class="status-badge status-badge-blue">⚡ DuckDB + Parquet Ready</span>'
    badges_html += '</div>'
    st.markdown(badges_html, unsafe_allow_html=True)

    tab_overview, tab_copilot = st.tabs([
        "📊 Overview & Quick Actions",
        "🤖 Ask Your Fleet / Sales Data",
    ])

    with tab_overview:
        @st.fragment(parallel=True)
        def render_home_kpis() -> None:
            st.markdown(f'### {icon("chart_bar", "#60A5FA")} Dataset at a Glance', unsafe_allow_html=True)
            numeric_cols = tuple(df.select_dtypes(include=['number']).columns.tolist())
            categorical_cols = tuple(df.select_dtypes(include=['object', 'category', 'string']).columns.tolist())
            kpis = compute_home_kpis_duckdb(
                st.session_state.get("parquet_path"),
                st.session_state.get("dataset_hash") or "",
                tuple(str(c) for c in df.columns),
                numeric_cols,
                categorical_cols,
                _df_fallback=df,
            )
            cols = st.columns(5)
            cols[0].metric("Total Rows", f"{kpis['rows']:,}")
            cols[1].metric("Columns", f"{kpis['columns']}")
            cols[2].metric("Numeric", f"{kpis['numeric']}")
            cols[3].metric("Categorical", f"{kpis['categorical']}")
            cols[4].metric("Completeness", f"{kpis['completeness']:.1f}%")

        @st.fragment(parallel=True)
        def render_data_preview() -> None:
            st.markdown(f'### {icon("eye", "#60A5FA")} Data Preview', unsafe_allow_html=True)
            st.dataframe(df.head(10), use_container_width=True, height=350)

        render_home_kpis()
        st.markdown("---")
        render_data_preview()
        st.markdown("---")

        # Quick navigation — matching HTML's colored quick action cards
        st.markdown(f'### {icon("rocket", "#F59E0B")} Quick Actions — One Click Away', unsafe_allow_html=True)
    
        if st.session_state.is_automotive_data:
            col1, col2, col3, col4, col5 = st.columns(5)
        else:
            col1, col2, col3, col4 = st.columns(4)
    
        with col1:
            st.markdown(f"""
            <div class="feature-card" style="border-top: 2px solid rgba(255,255,255,0.1);">
                <div class="icon-container icon-container-blue">
                    {icon("dashboard", "#60A5FA")}
                </div>
                <div class="feature-title">Dashboard Builder</div>
                <div class="feature-desc">Create Power BI-style interactive charts and KPI dashboards</div>
                <div class="feature-arrow" style="color:#60A5FA;">Open Dashboard →</div>
            </div>
            """, unsafe_allow_html=True)
            st.page_link("pages/1_📊_Dashboard.py", label="Open Dashboard →", use_container_width=True)
    
        with col2:
            st.markdown(f"""
            <div class="feature-card" style="border-top: 2px solid rgba(255,255,255,0.1);">
                <div class="icon-container icon-container-green">
                    {icon("search", "#10B981")}
                </div>
                <div class="feature-title">Data Explorer</div>
                <div class="feature-desc">Filter, profile, and clean your data with one-click tools</div>
                <div class="feature-arrow" style="color:#10B981;">Open Explorer →</div>
            </div>
            """, unsafe_allow_html=True)
            st.page_link("pages/2_🔍_Data_Explorer.py", label="Open Explorer →", use_container_width=True)
    
        if st.session_state.is_automotive_data:
            with col3:
                st.markdown(f"""
                <div class="feature-card" style="border-top: 2px solid rgba(255,255,255,0.1); box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.2);">
                    <div class="icon-container icon-container-red">
                        {icon("racing", "#EF4444")}
                    </div>
                    <div class="feature-title">Vehicle Analytics</div>
                    <div class="feature-desc">Specialized automotive analysis — fuel, battery, emissions</div>
                    <div class="feature-arrow" style="color:#EF4444;">Open Analytics →</div>
                </div>
                """, unsafe_allow_html=True)
                st.page_link("pages/3_🚗_Vehicle_Analytics.py", label="Open Analytics →", use_container_width=True)
            
            breeze_col, fixer_col = col4, col5
        else:
            breeze_col, fixer_col = col3, col4
    
        with breeze_col:
            st.markdown(f"""
            <div class="feature-card" style="border-top: 2px solid rgba(255,255,255,0.1);">
                <div class="icon-container icon-container-purple">
                    {icon("brain", "#8B5CF6")}
                </div>
                <div class="feature-title">Breeze AI</div>
                <div class="feature-desc">Automated insights, anomaly detection, and smart suggestions</div>
                <div class="feature-arrow" style="color:#8B5CF6;">Run AI Analysis →</div>
            </div>
            """, unsafe_allow_html=True)
            st.page_link("pages/4_🤖_Breeze_AI.py", label="Open Breeze AI →", use_container_width=True)

        with fixer_col:
            st.markdown(f"""
            <div class="feature-card" style="border-top: 2px solid rgba(255,255,255,0.1);">
                <div class="icon-container icon-container-orange">
                    {icon("wrench", "#F97316")}
                </div>
                <div class="feature-title">Smart Fixer</div>
                <div class="feature-desc">Fix severely broken datasets, wrong delimiters, and types</div>
                <div class="feature-arrow" style="color:#F97316;">Fix Data →</div>
            </div>
            """, unsafe_allow_html=True)
            st.page_link("pages/5_🛠️_Smart_Data_Fixer.py", label="Open Data Fixer →", use_container_width=True)

        # Story Director — always visible as a full-width card below
        st.markdown(f"""
        <div class="feature-card" style="border-top: 2px solid rgba(34,211,238,0.4);
                    background: linear-gradient(135deg, rgba(6,182,212,0.06), rgba(139,92,246,0.04));">
            <div style="display:flex; align-items:center; gap:1rem;">
                {icon_badge("film", "cyan", "#22D3EE", 48)}
                <div>
                    <div class="feature-title">Data Story Director</div>
                    <div class="feature-desc">Auto-generate a cinematic, chapter-by-chapter narrative from your data — a feature no other analytics tool has</div>
                    <div class="feature-arrow" style="color:#22D3EE;">Generate Story →</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.page_link("pages/11_🎭_Data_Story_Director.py", label="Open Story Director →", use_container_width=True)

    with tab_copilot:
        st.markdown(f'### {icon("chat", "#8B5CF6")} Ask Your Fleet / Sales Data', unsafe_allow_html=True)
        st.markdown("*Ask natural-language questions — answered offline via TF-IDF, DuckDB (`LIMIT 500`), Decision-Tree rules & ANOVA (or optional Cloud LLM SQL).*")
        render_copilot_tab(
            df,
            parquet_path=st.session_state.get("parquet_path"),
            dataset_name=st.session_state.get("dataset_name") or "dataset",
            key_prefix="home",
        )

else:
    # No data loaded — show feature showcase
    st.markdown(f'### {icon("rocket", "#F59E0B")} Get Started', unsafe_allow_html=True)
    st.info("👈 **Upload a dataset** or **load a sample** from the sidebar to begin your analysis.")
    
    st.markdown("---")
    
    # Feature showcase — matching HTML's bordered feature cards
    st.markdown(f'### {icon("sparkles", "#F59E0B")} Platform Capabilities', unsafe_allow_html=True)
    st.markdown(f'<p style="color:#94A3B8; margin-bottom:2rem;">Everything you need to turn raw automotive telemetry into actionable intelligence, without writing a single line of SQL or Python.</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card-bordered border-blue" style="margin-bottom:1rem;">
            <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1rem;">
                <div class="icon-container icon-container-blue" style="margin-bottom:0;">
                    {icon("dashboard", "#60A5FA")}
                </div>
                <div class="feature-title" style="font-size:1.15rem; margin-bottom:0;">Power BI-Style Dashboard</div>
            </div>
            <div class="feature-desc" style="margin-bottom:1rem; line-height:1.7;">
                Build interactive multi-chart dashboards with bar, line, scatter, pie, box, heatmap, and more. 
                Choose axes, aggregations, and color groupings — all with drag-and-drop simplicity.
            </div>
            <div class="why-badge">
                {icon("lightbulb", "#FBBF24", 16)} <div><strong>Why use this:</strong> Quickly visualize trends and patterns across any vehicle dataset without exporting to external BI tools.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="feature-card-bordered border-green">
            <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1rem;">
                <div class="icon-container icon-container-green" style="margin-bottom:0;">
                    {icon("search", "#10B981")}
                </div>
                <div class="feature-title" style="font-size:1.15rem; margin-bottom:0;">Smart Data Explorer & Cleaning</div>
            </div>
            <div class="feature-desc" style="margin-bottom:1rem; line-height:1.7;">
                Profile every column, detect quality issues (missing values, duplicates, outliers, wrong types), 
                and fix everything with a single click. Full data quality scoring included.
            </div>
            <div class="why-badge">
                {icon("lightbulb", "#FBBF24", 16)} <div><strong>Why use this:</strong> Clean data produces reliable insights. This tool finds and fixes hidden structural issues you might miss manually.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-card-bordered border-red" style="margin-bottom:1rem;">
            <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1rem;">
                <div class="icon-container icon-container-red" style="margin-bottom:0;">
                    {icon("racing", "#EF4444")}
                </div>
                <div class="feature-title" style="font-size:1.15rem; margin-bottom:0;">Automotive-Specific Analytics</div>
            </div>
            <div class="feature-desc" style="margin-bottom:1rem; line-height:1.7;">
                Purpose-built analyzers for fuel efficiency, EV battery health, vehicle reliability scoring, 
                emissions profiling, and engine performance curves. Auto-detects relevant columns instantly.
            </div>
            <div class="why-badge">
                {icon("lightbulb", "#FBBF24", 16)} <div><strong>Why use this:</strong> Domain-specific insights that generic analytics tools can't provide — tailored specifically for automotive engineers.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="feature-card-bordered border-purple">
            <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1rem;">
                <div class="icon-container icon-container-purple" style="margin-bottom:0;">
                    {icon("brain", "#8B5CF6")}
                </div>
                <div class="feature-title" style="font-size:1.15rem; margin-bottom:0;">Breeze AI Automated Intelligence</div>
            </div>
            <div class="feature-desc" style="margin-bottom:1rem; line-height:1.7;">
                One-click full dataset analysis: statistical summaries in plain English, correlation discovery, 
                anomaly detection (Isolation Forest + Z-Score), and auto-suggested visualizations.
            </div>
            <div class="why-badge">
                {icon("lightbulb", "#FBBF24", 16)} <div><strong>Why use this:</strong> Get expert-level data insights and identify critical outliers in seconds — no statistics or machine learning background required.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Footer — matching HTML footer
st.markdown("---")
st.markdown(f"""
<div style="text-align: center; color: #475569; font-size: 0.75rem; padding: 1rem 0;
            border-top: 1px solid rgba(255,255,255,0.05);">
    AutoAnalytics Pro v2.0 • Built for Automotive Data Analysts • Powered by Streamlit, DuckDB & Plotly
</div>
""", unsafe_allow_html=True)
