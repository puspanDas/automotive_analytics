"""
🔗 Data Blender — Cross-Domain Data Blending Tool
Allows users to merge secondary datasets (e.g., financial/general data) with their primary dataset.
"""

import streamlit as st
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

st.set_page_config(page_title="Data Blender — AutoAnalytics Pro", page_icon="🔗", layout="wide")

from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand

apply_theme()
t = get_current_theme()

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

st.markdown(f'# {icon("link", t["accent_primary"])} Data Blender', unsafe_allow_html=True)
st.markdown("*Merge financial, sales, or general datasets with your primary telematics data seamlessly.*")

# Check for primary data
if st.session_state.get('df') is None:
    st.warning("⚠️ No primary dataset loaded. Please go to the **Home page** to upload your main dataset first.")
    st.stop()

df_primary = st.session_state.df

st.markdown("### Step 1: Current Primary Dataset")
st.dataframe(df_primary.head(3), use_container_width=True)
st.caption(f"**Shape:** {df_primary.shape[0]:,} rows, {df_primary.shape[1]} columns")

st.markdown("---")

st.markdown("### Step 2: Upload Secondary Dataset to Merge")
uploaded_file = st.file_uploader("Upload CSV, Excel, or JSON", type=['csv', 'xlsx', 'xls', 'json'])

if uploaded_file is not None:
    # Load secondary dataset
    try:
        if uploaded_file.name.endswith('.csv'):
            df_secondary = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            df_secondary = pd.read_json(uploaded_file)
        else:
            df_secondary = pd.read_excel(uploaded_file)
            
        st.success(f"Successfully loaded secondary dataset: **{uploaded_file.name}**")
        st.dataframe(df_secondary.head(3), use_container_width=True)
        st.caption(f"**Shape:** {df_secondary.shape[0]:,} rows, {df_secondary.shape[1]} columns")
        
        st.markdown("---")
        
        st.markdown("### Step 3: Configure the Join")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            join_type = st.selectbox("🔗 Join Type", ["inner", "left", "right", "outer"], 
                                     help="Inner: Keep only matching rows. Left: Keep all primary rows. Right: Keep all secondary rows. Outer: Keep everything.")
        with col2:
            left_key = st.selectbox("🔑 Primary Dataset Key", df_primary.columns, 
                                    help="The column in your main dataset to match on (e.g., VIN)")
        with col3:
            right_key = st.selectbox("🔑 Secondary Dataset Key", df_secondary.columns,
                                     help="The matching column in your uploaded dataset (e.g., Vehicle_ID)")
                                     
        if st.button("🔄 Merge Datasets", type="primary", use_container_width=True):
            with st.spinner("Blending data..."):
                try:
                    df_blended = pd.merge(df_primary, df_secondary, left_on=left_key, right_on=right_key, how=join_type)
                    st.session_state.df = df_blended
                    st.session_state.blended = True
                    
                    st.success("✅ **Datasets successfully merged!**")
                    st.markdown("""
                    <div class="insight-card info">
                        The blended dataset is now set as your active dataset across all tools. 
                        You can now navigate to Dashboard Builder or Breeze AI to analyze the combined data!
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### Blended Preview")
                    st.dataframe(df_blended.head(), use_container_width=True)
                    st.caption(f"**New Shape:** {df_blended.shape[0]:,} rows, {df_blended.shape[1]} columns")
                    
                except Exception as e:
                    st.error(f"⚠️ Failed to merge datasets: {str(e)}")
                    st.info("Check if the data types of the join keys match (e.g., both strings or both integers).")
            
    except Exception as e:
        st.error(f"⚠️ Failed to read uploaded file: {str(e)}")
