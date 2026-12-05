"""
ask_data_copilot.py — AI-powered "Ask Your Fleet / Sales Data" Text-to-SQL Copilot.

Translates natural-language questions into validated read-only DuckDB SELECT
queries (LIMIT 500), executes them against the active dataset's Parquet cache
outside Python's GIL, displays results with st.dataframe, and auto-generates
themed Plotly visualizations when applicable.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

if TYPE_CHECKING:
    import plotly.graph_objects as go

from utils.duckdb_engine import (
    HAS_DUCKDB,
    get_compute_semaphore,
    get_table_schema,
    query,
    register_table,
)

logger = logging.getLogger(__name__)

MAX_COPILOT_ROWS = 500

DANGEROUS_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "ATTACH",
    "DETACH",
    "COPY",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "MERGE",
    "GRANT",
    "REVOKE",
    "PRAGMA",
    "EXPORT",
    "IMPORT",
    "LOAD",
    "INSTALL",
    "CALL",
    "EXEC",
    "EXECUTE",
    "VACUUM",
)

_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\r\n]*")
_LIMIT_TAIL_RE = re.compile(r"\bLIMIT\s+(\d+)\s*$", flags=re.IGNORECASE)


def _read_secret_or_env(key: str) -> str:
    """Safely look up an API key from environment variables or st.secrets."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        secret_val = st.secrets.get(key, "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


@st.cache_resource(show_spinner=False)
def _init_gemini_client(api_key: str) -> tuple[str | None, Any]:
    """Initialize and cache a Gemini client once across all sessions."""
    if not api_key:
        return None, None
    try:
        from google import genai  # type: ignore[import-not-found]
        return "gemini_genai", genai.Client(api_key=api_key)
    except Exception:
        pass
    try:
        import google.generativeai as genai_legacy  # type: ignore[import-not-found]
        genai_legacy.configure(api_key=api_key)
        return "gemini_legacy", genai_legacy.GenerativeModel("gemini-2.0-flash")
    except Exception as exc:
        logger.warning("Could not initialize Gemini client: %s", exc)
        return None, None


@st.cache_resource(show_spinner=False)
def _init_openai_client(api_key: str) -> tuple[str | None, Any]:
    """Initialize and cache an OpenAI client once across all sessions."""
    if not api_key:
        return None, None
    try:
        import openai  # type: ignore[import-not-found]
        return "openai", openai.OpenAI(api_key=api_key)
    except Exception as exc:
        logger.warning("Could not initialize OpenAI client: %s", exc)
        return None, None


def get_llm_client() -> tuple[str | None, Any]:
    """Return a cached LLM client from OPENAI_API_KEY or GEMINI_API_KEY."""
    openai_key = _read_secret_or_env("OPENAI_API_KEY")
    if openai_key:
        provider, client = _init_openai_client(openai_key)
        if client is not None:
            return provider, client

    gemini_key = _read_secret_or_env("GEMINI_API_KEY")
    if gemini_key:
        provider, client = _init_gemini_client(gemini_key)
        if client is not None:
            return provider, client

    return None, None


def validate_sql(sql: str, max_rows: int = MAX_COPILOT_ROWS) -> tuple[bool, str]:
    """Validate that generated SQL is a single read-only DuckDB SELECT query.

    Strictly blocks DDL/DML/filesystem keywords (DROP, DELETE, UPDATE, INSERT,
    ALTER, ATTACH, COPY, etc.) and enforces a row limit of ``LIMIT 500``.
    """
    if not sql or not sql.strip():
        return False, "Empty SQL query returned by the model."

    cleaned = _FENCE_RE.sub("", sql).strip()
    cleaned = _BLOCK_COMMENT_RE.sub(" ", cleaned)
    cleaned = _LINE_COMMENT_RE.sub(" ", cleaned).strip()
    cleaned = cleaned.rstrip(";").strip()

    if not cleaned:
        return False, "Empty SQL query after stripping comments."

    if ";" in cleaned:
        return False, "Blocked: multiple SQL statements are not allowed."

    upper_sql = cleaned.upper()
    if not (upper_sql.startswith("SELECT ") or upper_sql.startswith("SELECT\n") or upper_sql.startswith("WITH ")):
        return False, "Blocked: only read-only SELECT queries are permitted."

    if upper_sql.startswith("WITH ") and not re.search(r"\bSELECT\b", upper_sql):
        return False, "Blocked: CTE must contain a SELECT statement."

    # Strip quoted literals before keyword scanning so valid filter values like 'updated' aren't rejected
    unquoted = re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", " ", cleaned)
    for kw in DANGEROUS_KEYWORDS:
        if re.search(rf"\b{kw}\b", unquoted, flags=re.IGNORECASE):
            return False, f"Blocked dangerous SQL keyword: {kw}"

    limit_match = _LIMIT_TAIL_RE.search(cleaned)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > max_rows:
            cleaned = _LIMIT_TAIL_RE.sub(f"LIMIT {max_rows}", cleaned)
    else:
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return True, cleaned


def _build_sql_prompt(question: str, schema: dict[str, Any]) -> tuple[str, str]:
    """Build system and user prompts containing dynamic schema + 3 sample rows."""
    col_lines = [
        f'  - "{col}" ({dtype})'
        for col, dtype in zip(schema["columns"], schema.get("duckdb_types", schema["dtypes"]))
    ]
    sample_json = json.dumps(schema.get("sample_rows", []), default=str, indent=2)

    system_prompt = (
        "You are an expert DuckDB SQL data analyst for an automotive fleet & sales analytics platform.\n"
        "Convert the user's natural-language question into ONE valid, read-only DuckDB SELECT SQL query.\n\n"
        "STRICT RULES:\n"
        "1. Query ONLY the table named `dataset`.\n"
        "2. Output ONLY the raw SQL query — no markdown fences, no explanations, no commentary.\n"
        "3. Use double quotes around column names that contain spaces or special characters.\n"
        "4. Query must be read-only (SELECT only) and include LIMIT 500 (or smaller).\n"
        "5. Never use DROP, DELETE, UPDATE, INSERT, ALTER, ATTACH, COPY, or CREATE.\n"
    )
    user_prompt = (
        f"Table: dataset ({schema.get('row_count', 0):,} total rows)\n"
        f"Columns:\n" + "\n".join(col_lines) + "\n\n"
        f"Sample rows (first 3):\n{sample_json}\n\n"
        f"Question: {question}\n"
        "SQL:"
    )
    return system_prompt, user_prompt


def generate_sql(question: str, schema: dict[str, Any], provider: str, client: Any) -> str:
    """Ask the configured LLM to produce a DuckDB SELECT SQL query."""
    system_prompt, user_prompt = _build_sql_prompt(question, schema)

    if provider == "openai":
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,
            max_tokens=400,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw_text = response.choices[0].message.content or ""
    elif provider == "gemini_genai":
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=f"{system_prompt}\n{user_prompt}",
        )
        raw_text = getattr(response, "text", "") or ""
    elif provider == "gemini_legacy":
        response = client.generate_content(f"{system_prompt}\n{user_prompt}")
        raw_text = getattr(response, "text", "") or ""
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    return _FENCE_RE.sub("", raw_text).strip()


def _is_date_like_series(series: pd.Series, col_name: str) -> bool:
    """Detect datetime columns or ISO-like date string columns for line charts."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    name_l = col_name.lower()
    if any(tok in name_l for tok in ("date", "time", "month", "year", "day", "timestamp")):
        if pd.api.types.is_numeric_dtype(series):
            return "year" in name_l or "month" in name_l
        sample = series.dropna().astype(str).head(10)
        if len(sample) > 0:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            return bool(parsed.notna().mean() >= 0.8)
    return False


def auto_chart(result_df: pd.DataFrame, question: str = "") -> "go.Figure | None":
    """Automatically build a themed Plotly figure when query output is chartable."""
    if result_df is None or result_df.empty or result_df.shape[1] < 2 or len(result_df) < 2:
        return None

    try:
        import plotly.express as px
        from utils.chart_builder import _apply_theme, _build_chart_colors
    except ImportError:
        return None

    colors = _build_chart_colors()
    numeric_cols = result_df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        return None

    non_numeric_cols = [c for c in result_df.columns if c not in numeric_cols]
    date_cols = [c for c in result_df.columns if _is_date_like_series(result_df[c], str(c))]
    cat_cols = [c for c in non_numeric_cols if c not in date_cols]

    title = question.strip().rstrip("?")[:80] if question else "Copilot Query Visualization"

    try:
        if date_cols and numeric_cols:
            x_col = date_cols[0]
            y_col = numeric_cols[0] if numeric_cols[0] != x_col else (numeric_cols[1] if len(numeric_cols) > 1 else None)
            if y_col:
                color_col = cat_cols[0] if cat_cols and result_df[cat_cols[0]].nunique() <= 10 else None
                plot_df = result_df.sort_values(x_col)
                fig = px.line(
                    plot_df,
                    x=x_col,
                    y=y_col,
                    color=color_col,
                    markers=True,
                    title=title,
                    color_discrete_sequence=colors,
                )
                return _apply_theme(fig, height=400)

        if cat_cols and numeric_cols:
            x_col = cat_cols[0]
            y_col = numeric_cols[0]
            plot_df = result_df.head(30)
            color_col = cat_cols[1] if len(cat_cols) > 1 and result_df[cat_cols[1]].nunique() <= 10 else x_col
            fig = px.bar(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_col if plot_df[color_col].nunique() <= 15 else None,
                title=title,
                color_discrete_sequence=colors,
            )
            return _apply_theme(fig, height=400)

        if len(numeric_cols) >= 2:
            x_col, y_col = numeric_cols[0], numeric_cols[1]
            fig = px.scatter(
                result_df,
                x=x_col,
                y=y_col,
                title=title,
                opacity=0.75,
                color_discrete_sequence=colors,
            )
            return _apply_theme(fig, height=400)
    except Exception as exc:
        logger.debug("Auto-chart skipped: %s", exc)
        return None

    return None


def _render_message_payload(msg: dict[str, Any], msg_idx: int) -> None:
    """Render a stored copilot message (SQL expander, DataFrame, and optional Plotly chart)."""
    if msg.get("content"):
        st.markdown(msg["content"])
    if msg.get("sql"):
        with st.expander("Generated DuckDB SQL", expanded=False):
            st.code(msg["sql"], language="sql")
    result_df = msg.get("dataframe")
    if isinstance(result_df, pd.DataFrame) and not result_df.empty:
        st.dataframe(result_df, use_container_width=True, height=min(360, 42 + 35 * min(len(result_df), 8)))
    fig = msg.get("figure")
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, key=f"copilot_chart_{msg_idx}")


@st.fragment
def render_copilot_tab(
    df: pd.DataFrame,
    parquet_path: str | None = None,
    dataset_name: str = "dataset",
    key_prefix: str = "home",
) -> None:
    """Render the isolated Ask Your Fleet / Sales Data AI copilot chat interface."""
    if df is None or df.empty:
        st.info("Load a dataset first to start asking questions.")
        return

    if not parquet_path or not os.path.exists(parquet_path):
        parquet_path, _ = register_table(df, table_name="dataset", dataset_name=dataset_name)

    engine_label = "DuckDB Parquet engine" if HAS_DUCKDB else "SQLite fallback (`pip install duckdb` for multi-threaded Parquet)"
    if not HAS_DUCKDB:
        st.info("ℹ️ `duckdb` is not installed yet — running read-only SQL via built-in SQLite fallback. Install `duckdb` for C++ Parquet speed.")

    provider, client = get_llm_client()
    if client is None:
        st.warning(
            "⚠️ **No AI API key configured.** Set `OPENAI_API_KEY` or `GEMINI_API_KEY` "
            "(as an environment variable or in `.streamlit/secrets.toml`) for natural-language SQL generation. "
            "You can still run read-only `SELECT ... FROM dataset` queries directly below!"
        )
        with st.expander("Preview extracted dataset schema (sent to the LLM when configured)", expanded=False):
            schema_preview = get_table_schema(df, parquet_path=parquet_path)
            st.json(
                {
                    "columns": dict(zip(schema_preview["columns"], schema_preview["duckdb_types"])),
                    "row_count": schema_preview["row_count"],
                    "sample_rows": schema_preview["sample_rows"],
                }
            )

    history_key = f"copilot_history_{key_prefix}"
    if history_key not in st.session_state:
        st.session_state[history_key] = []

    header_col, clear_col = st.columns([5, 1])
    with header_col:
        if client is not None:
            provider_label = "OpenAI (`gpt-4o-mini`)" if provider == "openai" else "Gemini (`gemini-2.0-flash`)"
            st.caption(f"Connected to {provider_label} • Read-only {engine_label} (`LIMIT {MAX_COPILOT_ROWS}`)")
        else:
            st.caption(f"Direct SQL mode (no LLM key) • Read-only {engine_label} (`LIMIT {MAX_COPILOT_ROWS}`)")
    with clear_col:
        if st.button("Clear Chat", key=f"{key_prefix}_copilot_clear", use_container_width=True):
            st.session_state[history_key] = []

    for idx, msg in enumerate(st.session_state[history_key]):
        with st.chat_message(msg["role"]):
            _render_message_payload(msg, idx)

    prompt = st.chat_input(
        "Ask about your fleet/sales data (or enter a SELECT query on `dataset`)...",
        key=f"{key_prefix}_copilot_chat_input",
    )
    if not prompt:
        return

    user_msg = {"role": "user", "content": prompt}
    st.session_state[history_key].append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Translating question to SQL and querying dataset..."):
            try:
                if client is None:
                    stripped = prompt.strip()
                    if stripped.upper().startswith(("SELECT ", "WITH ")):
                        raw_sql = stripped
                    else:
                        err_text = (
                            "⚠️ No `OPENAI_API_KEY` or `GEMINI_API_KEY` is configured to translate natural language. "
                            "Either configure a key or type a direct `SELECT ... FROM dataset` query."
                        )
                        st.warning(err_text)
                        st.session_state[history_key].append({"role": "assistant", "content": err_text})
                        return
                else:
                    schema = get_table_schema(df, parquet_path=parquet_path)
                    raw_sql = generate_sql(prompt, schema, provider, client)

                is_valid, validated_or_err = validate_sql(raw_sql, max_rows=MAX_COPILOT_ROWS)

                if not is_valid:
                    err_text = f"❌ SQL validation failed: {validated_or_err}"
                    st.error(err_text)
                    st.session_state[history_key].append(
                        {"role": "assistant", "content": err_text, "sql": raw_sql}
                    )
                    return

                sem = get_compute_semaphore()
                with sem:
                    result_df = query(
                        validated_or_err,
                        table_name="dataset",
                        parquet_path=parquet_path,
                        df=df,
                    )

                fig = auto_chart(result_df, question=prompt)
                summary = f"Returned **{len(result_df):,}** rows × **{result_df.shape[1]}** columns."
                assistant_msg = {
                    "role": "assistant",
                    "content": summary,
                    "sql": validated_or_err,
                    "dataframe": result_df,
                    "figure": fig,
                }
                st.session_state[history_key].append(assistant_msg)
                _render_message_payload(assistant_msg, len(st.session_state[history_key]) - 1)
            except Exception as exc:
                logger.exception("Copilot query execution failed")
                err_text = f"⚠️ Query execution failed: {exc}"
                st.error(err_text)
                st.session_state[history_key].append({"role": "assistant", "content": err_text})
