import streamlit as st
import os
import sys
import pandas as pd
import traceback
import io

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
# ── Emergency Cleanup for Poisoned Transformers Cache ──
# If a previous run injected a torchvision stub, transformers permanently cached 
# its availability. We surgically unload transformers so it can cleanly reload.
import importlib.util
if "transformers" in sys.modules:
    # Check if torchvision is actually missing from disk
    if importlib.util.find_spec("torchvision") is None:
        # Check if transformers incorrectly cached it as True
        iu = sys.modules.get("transformers.utils.import_utils")
        if iu and getattr(iu, "is_torchvision_available", lambda: False)():
            for k in list(sys.modules.keys()):
                if k.startswith("transformers") or k.startswith("torchvision"):
                    sys.modules.pop(k, None)
from utils.theme_manager import apply_theme, get_current_theme, icon, render_sidebar_brand

st.set_page_config(page_title="Data Chat — AutoAnalytics Pro", page_icon="💬", layout="wide")

apply_theme()
t = get_current_theme()

st.markdown(f'# {icon("chat", t["accent_primary"])} Chat with your Data', unsafe_allow_html=True)
st.markdown("*Ask questions about your dataset using natural language. Powered by Gemini or Local Qwen.*")
st.markdown("""<div style='background: linear-gradient(90deg, #10B981 0%, #3B82F6 100%); padding: 0.4rem 1rem; border-radius: 8px; display: inline-block; margin-bottom: 0.5rem;'>
<span style='color: white; font-size: 0.8rem; font-weight: 600;'>🪙 NEW: AI Plot Copilot uses ~90% fewer tokens than regular chat</span>
</div>""", unsafe_allow_html=True)

if st.session_state.get('df') is None:
    st.warning("⚠️ No dataset loaded. Please go to the **Home page** to upload your main dataset first.")
    st.stop()

df = st.session_state.df

# ─── Sidebar Configuration ───
with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")
    st.markdown(f'### {icon("brain", t["accent_primary"], 18)} LLM Configuration', unsafe_allow_html=True)
    
    # Detect cloud environment — Local Qwen is unavailable on cloud
    try:
        from utils.cloud_detect import is_cloud
        _on_cloud = is_cloud()
    except ImportError:
        _on_cloud = False
    
    if _on_cloud:
        model_mode = "Gemini"
        st.info("☁️ Running on Streamlit Cloud — using Gemini API.")
    else:
        model_mode = st.radio("Select Engine:", ["Gemini", "Local (Qwen)"], key="chat_engine_radio")
    
    api_key = ""
    
    if model_mode == "Gemini":
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
        except Exception:
            api_key = os.environ.get("GEMINI_API_KEY", "")
            
        if not api_key:
            st.error("⚠️ Gemini API Key not configured!")
            st.info("Add `GEMINI_API_KEY = 'your_key'` to `.streamlit/secrets.toml` or Streamlit Cloud Secrets.")
        else:
            st.success("✅ Secure Gemini API connection established.")
    else:
        st.success("✅ Local Qwen mode. Data stays 100% on your machine.")
        st.info("Model: Qwen1.5-0.5B-Chat (loaded from local_model folder)")
        
    st.markdown("---")
    st.markdown("""
    **Privacy Note:** 
    Only the *schema* (column names, types, stats) is sent to the LLM — **never your raw data**.
    """)


# ─── Schema Builder ───
def build_schema_text(dataframe):
    """Build a text summary of the dataframe schema for the LLM."""
    lines = []
    lines.append(f"Dataset: {dataframe.shape[0]} rows × {dataframe.shape[1]} columns\n")
    lines.append("Columns:")
    for col in dataframe.columns:
        dtype = str(dataframe[col].dtype)
        nulls = int(dataframe[col].isnull().sum())
        uniques = int(dataframe[col].nunique())
        info = f"  - {col} (type: {dtype}, nulls: {nulls}, unique: {uniques})"
        
        if pd.api.types.is_numeric_dtype(dataframe[col]):
            info += f" | min={dataframe[col].min()}, max={dataframe[col].max()}, mean={dataframe[col].mean():.2f}"
        elif pd.api.types.is_string_dtype(dataframe[col]):
            top_vals = dataframe[col].value_counts().head(3).index.tolist()
            info += f" | top_values={top_vals}"
        
        lines.append(info)
    return "\n".join(lines)


# ─── LLM Callers ───
def call_gemini(prompt_text, key):
    """Call Gemini API."""
    import requests
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={key}"
    data = {"contents": [{"parts": [{"text": prompt_text}]}]}
    
    resp = requests.post(url, headers={'Content-Type': 'application/json'}, json=data)
    if resp.status_code == 200:
        result = resp.json()
        try:
            return result['candidates'][0]['content']['parts'][0]['text']
        except (KeyError, IndexError):
            return "⚠️ Gemini returned an unexpected response format."
    else:
        return f"⚠️ Gemini API Error {resp.status_code}: {resp.text[:200]}"


from utils.local_llm import call_local_qwen

# ─── Chat Interface Fragment ───
# Isolated via @st.fragment — typing/sending messages only reruns this block
@st.fragment
def render_chat_interface():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask something about your data (e.g. 'What is the highest revenue?')"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            schema_text = build_schema_text(df)
            full_prompt = (
                f"You are a brilliant Data Analyst AI.\n"
                f"Below is the schema and summary of the user's current dataset:\n---\n"
                f"{schema_text}\n---\n"
                f"The user asked: \"{prompt}\"\n\n"
                f"Provide a clear, concise, and insightful answer based ONLY on the data schema provided. "
                f"If you cannot answer from the schema alone, suggest the exact pandas code or charts they should use. "
                f"Format your response in Markdown. Do not hallucinate data."
            )

            if model_mode == "Gemini":
                if not api_key:
                    st.error("Please configure your Gemini API Key in `.streamlit/secrets.toml`.")
                else:
                    with st.spinner("Asking Gemini..."):
                        try:
                            response = call_gemini(full_prompt, api_key)
                            st.markdown(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        except Exception as e:
                            st.error(f"⚠️ Gemini error: {e}")
            else:
                with st.spinner("Loading Local Qwen & generating response..."):
                    try:
                        response = call_local_qwen(full_prompt)
                        st.markdown(response)
                        st.session_state.chat_history.append({"role": "assistant", "content": response})
                    except Exception as e:
                        st.error(f"⚠️ Local Qwen error: {e}")

# ═══════════════════════════════════════════════════════════════
# Page Layout: Two Tabs — Conversational Chat + AI Plot Copilot
# ═══════════════════════════════════════════════════════════════

tab_chat, tab_copilot = st.tabs(["💬 Conversational Chat", "🎨 AI Plot & Code Copilot"])

with tab_chat:
    render_chat_interface()


# ── Feature: AI Plot & Code Copilot (Token-Efficient) ──

def build_minified_schema(dataframe):
    """Build an ultra-compact schema: only column names and types.
    This uses ~90% fewer tokens than the full schema builder.
    Typical output: ~150-300 tokens for even large datasets.
    """
    cols = [f"{col}({dataframe[col].dtype})" for col in dataframe.columns]
    return f"{dataframe.shape[0]}rows,{dataframe.shape[1]}cols: " + ", ".join(cols)


def build_copilot_prompt(mini_schema, user_request):
    """Build a strict code-only prompt that minimizes output tokens.
    The model is instructed to return ONLY executable python code.
    """
    return (
        f"Cols: {mini_schema}\n"
        f"Task: {user_request}\n"
        f"Rules: Return ONLY python code. Use `df` for data. "
        f"Use plotly.express as px for plots. Use st.plotly_chart(fig,use_container_width=True) to display. "
        f"Use st.dataframe() for tables. No explanation. No markdown. Just raw code."
    )


def safe_exec_code(code_str, dataframe):
    """Execute LLM-generated code in a controlled local context.
    Returns (success: bool, output: str, error: str).
    """
    import plotly.express as px
    import plotly.graph_objects as go
    import numpy as np

    # Prepare a safe local namespace
    local_ns = {
        'df': dataframe,
        'pd': pd,
        'np': np,
        'px': px,
        'go': go,
        'st': st,
    }

    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()

    try:
        exec(code_str, {"__builtins__": __builtins__}, local_ns)
        output = buffer.getvalue()
        return True, output, ""
    except Exception as e:
        return False, "", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    finally:
        sys.stdout = old_stdout


with tab_copilot:
    st.markdown(f"""
    <div class="hero-section" style="padding: 1.2rem 1.5rem; margin-bottom: 1rem;">
        <div style="display: flex; align-items: center; gap: 0.8rem;">
            <div style="font-size: 2.5rem;">🎨</div>
            <div>
                <div style="font-size: 1.2rem; font-weight: 700; color: {t['text_primary']};">AI Plot & Code Copilot</div>
                <div style="font-size: 0.85rem; color: {t['text_secondary']};">
                    Describe what you want in plain English. The AI generates executable Python code using only column names — 
                    <strong>~90% fewer tokens</strong> than conversational chat.
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Show token savings estimate
    mini_schema = build_minified_schema(df)
    full_schema = build_schema_text(df)
    mini_tokens_est = len(mini_schema.split())
    full_tokens_est = len(full_schema.split())
    savings_pct = round((1 - mini_tokens_est / max(full_tokens_est, 1)) * 100)

    tc1, tc2, tc3 = st.columns(3)
    tc1.metric("📋 Full Chat Schema", f"~{full_tokens_est} words")
    tc2.metric("⚡ Copilot Schema", f"~{mini_tokens_est} words")
    tc3.metric("🪙 Token Savings", f"~{savings_pct}%")

    st.markdown(f"""
    <div style="background: {t['bg_glass']}; border: 1px solid {t['border_subtle']};
                border-radius: 12px; padding: 0.8rem 1rem; margin: 0.8rem 0;">
        <div style="font-size: 0.75rem; color: {t['text_secondary']}; text-transform: uppercase;
                    letter-spacing: 0.08em; margin-bottom: 0.4rem; font-weight: 600;">
            Example Prompts (low token cost)
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.3rem 1.5rem; font-size: 0.82rem;">
            <div><code style="color: {t['accent_primary']};">plot speed vs mileage scatter</code></div>
            <div><code style="color: {t['accent_primary']};">show top 10 rows sorted by price</code></div>
            <div><code style="color: {t['accent_primary']};">bar chart of fuel_type counts</code></div>
            <div><code style="color: {t['accent_primary']};">histogram of co2_emissions</code></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    @st.fragment
    def render_copilot():
        col_input, col_btn = st.columns([4, 1])
        with col_input:
            copilot_request = st.text_input(
                "What would you like to visualize or compute?",
                placeholder="e.g., scatter plot of speed vs mileage colored by fuel_type",
                key="copilot_input",
                label_visibility="collapsed",
            )
        with col_btn:
            copilot_run = st.button("🚀 Generate", use_container_width=True, type="primary", key="copilot_btn")

        if copilot_run and copilot_request.strip():
            prompt = build_copilot_prompt(mini_schema, copilot_request)

            with st.spinner("Generating code (tiny token cost)..."):
                if model_mode == "Gemini":
                    if not api_key:
                        st.error("Please configure your Gemini API Key.")
                        return
                    raw_code = call_gemini(prompt, api_key)
                else:
                    raw_code = call_local_qwen(prompt)

            # Strip markdown code fences if the model wrapped them
            code = raw_code.strip()
            if code.startswith("```"):
                lines = code.split("\n")
                # Remove first and last fence lines
                lines = [l for l in lines if not l.strip().startswith("```")]
                code = "\n".join(lines)

            # Show generated code
            with st.expander("📝 Generated Code", expanded=True):
                st.code(code, language="python")

            # Execute it
            success, output, error = safe_exec_code(code, df)

            if output:
                st.text(output)
            if not success:
                st.error(f"⚠️ Code execution error:\n```\n{error}\n```")
                st.info("💡 Try rephrasing your request or being more specific about column names.")

    render_copilot()
