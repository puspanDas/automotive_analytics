"""
5_🛠️_Smart_Data_Fixer.py — Explicit structural data fixer for severely broken datasets.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand

st.set_page_config(page_title="Smart Data Fixer — AutoAnalytics Pro", page_icon="🛠️", layout="wide")

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("wrench", t["accent_primary"])} Smart Data Fixer', unsafe_allow_html=True)
st.markdown("*Use this tool if your dataset loaded incorrectly (e.g. all data crammed into one column, wrong delimiters, or broken headers).*")

if st.session_state.get('df') is None or st.session_state.get('raw_bytes') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload a file.")
    st.stop()

raw_bytes = st.session_state.raw_bytes
df = st.session_state.df

st.markdown("---")
st.markdown("### 🔍 Current Dataset Preview")
st.dataframe(df.head(5), use_container_width=True)

# ── Smart Data Fixer Engine (From data_fixer.py) ──

def diagnose_data(raw_bytes, df):
    issues = []
    
    # 1. Single Column Issue
    if len(df.columns) == 1:
        single_col_values = df.iloc[:, 0].dropna().astype(str)
        if len(single_col_values) > 0:
            sample = '\n'.join(single_col_values.head(20).tolist())
            delimiter_counts = {
                'semicolon (;)': sample.count(';'),
                'tab (\t)': sample.count('\t'),
                'pipe (|)': sample.count('|'),
                'comma (,)': sample.count(',')
            }
            dominant = max(delimiter_counts, key=delimiter_counts.get)
            if delimiter_counts[dominant] > 0:
                issues.append({
                    'code': 'SINGLE_COLUMN',
                    'severity': 'critical',
                    'description': f'All data is crammed into a single column. Detected embedded {dominant} delimiters.',
                    'action': f'Force split column using {dominant}'
                })
    
    # 2. Unnamed headers
    unnamed_cols = [c for c in df.columns if str(c).startswith('Unnamed:') or str(c).strip() == '']
    if unnamed_cols:
        issues.append({
            'code': 'UNNAMED_HEADERS',
            'severity': 'warning',
            'description': f'{len(unnamed_cols)} column(s) have missing or auto-generated names.',
            'action': 'Rename to Column_1, Column_2, etc.'
        })
        
    return issues

def apply_data_fixes(raw_bytes, df, issues):
    fixes_applied = []
    issue_codes = set(i['code'] for i in issues)
    
    # Universal Fix for SINGLE_COLUMN using csv.reader
    if 'SINGLE_COLUMN' in issue_codes and len(df.columns) == 1:
        try:
            col_name = str(df.columns[0])
            counts = {';': col_name.count(';'), '\t': col_name.count('\t'), '|': col_name.count('|'), ',': col_name.count(',')}
            detected_sep = max(counts, key=counts.get)
            if counts[detected_sep] > 0:
                lines = [col_name] + df.iloc[:, 0].astype(str).tolist()
                reader = csv.reader(lines, delimiter=detected_sep)
                parsed_data = list(reader)
                
                if len(parsed_data) > 1:
                    header = parsed_data[0]
                    rows = []
                    for row in parsed_data[1:]:
                        if len(row) > len(header):
                            row = row[:len(header)]
                        elif len(row) < len(header):
                            row = row + [None] * (len(header) - len(row))
                        rows.append(row)
                    df = pd.DataFrame(rows, columns=header)
                    
                    # Convert string columns to numeric where possible
                    for col in df.columns:
                        try:
                            df[col] = pd.to_numeric(df[col], errors='raise')
                        except (ValueError, TypeError):
                            pass
                        
                    fixes_applied.append(f'Extracted {len(df.columns)} columns from single column using "{detected_sep}" delimiter')
        except Exception as e:
            st.error(f"Universal split failed: {e}")
            
    # Fix unnamed / empty headers
    if 'UNNAMED_HEADERS' in issue_codes:
        new_cols = []
        unnamed_counter = 1
        for col in df.columns:
            if str(col).startswith('Unnamed:') or str(col).strip() == '':
                new_cols.append(f'Column_{unnamed_counter}')
                unnamed_counter += 1
            else:
                new_cols.append(col)
        df.columns = new_cols
        fixes_applied.append(f'Renamed {unnamed_counter - 1} unnamed columns')

    # Deduplicate columns
    seen = {}
    new_names = []
    dups = 0
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            new_names.append(f"{col}_{seen[col]}")
            dups += 1
        else:
            seen[col] = 1
            new_names.append(col)
    df.columns = new_names
    if dups > 0:
        fixes_applied.append('Deduplicated column names')

    return df, fixes_applied

st.markdown("---")
st.markdown("### 🩺 Diagnosis Engine")

with st.spinner("Diagnosing structural issues..."):
    issues = diagnose_data(raw_bytes, df)
    
if not issues and len(df.columns) > 1:
    st.success("✅ **No critical structural issues detected.** If the preview looks good, your data is ready for analysis!")
else:
    if issues:
        for issue in issues:
            severity_icon = "🚨" if issue['severity'] == 'critical' else "⚠️"
            st.error(f"{severity_icon} **{issue['description']}**")
    else:
        st.warning("⚠️ Data has 1 column but no specific delimiter was heavily detected. You may still try forcing a fix.")
    
    st.markdown("---")
    st.markdown("### 🚀 One-Click Structural Fix")
    st.markdown("Click below to run the heavy-duty Smart Data Fixer engine to reconstruct your dataset.")
    
    if st.button("⚡ FIX DATASET STRUCTURE", use_container_width=True, type="primary"):
        with st.spinner("Applying universal fixes..."):
            fixed_df, logs = apply_data_fixes(raw_bytes, df, issues if issues else [{'code': 'SINGLE_COLUMN'}])
            
            if fixed_df is not None:
                st.session_state.df = fixed_df
                st.session_state.original_df = fixed_df.copy()
                st.success("✅ **Dataset fixed successfully!**")
                for log in logs:
                    st.info(f"🔧 {log}")
                
                st.markdown("### 👀 New Data Preview")
                st.dataframe(fixed_df.head(5), use_container_width=True)
                st.button("🔄 Reload App with Fixed Data", type="secondary", on_click=lambda: st.rerun())
