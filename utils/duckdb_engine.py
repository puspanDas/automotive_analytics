"""
duckdb_engine.py — Multi-user DuckDB + Parquet query engine and concurrency guardrails.

Provides:
- Thread-safe shared DuckDB engine (@st.cache_resource) executing read-only
  multi-threaded C++ queries via per-query cursors against Parquet files.
- Atomic CSV/DataFrame -> Parquet conversion (.parquet_cache/<hash>.parquet) so
  simultaneous users share immutable Parquet caches without overwriting each other.
- @st.cache_data(ttl=600) cached KPI, chart GROUP BY, profiling, and filter queries
  keyed on content hash rather than mutable session state.
- threading.Semaphore(2) in @st.cache_resource to bound concurrent CPU-heavy workloads.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sqlite3
import tempfile
import threading
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:  # pragma: no cover - handled gracefully when duckdb is not yet installed
    duckdb = None  # type: ignore[assignment]
    HAS_DUCKDB = False

try:
    from utils.cloud_detect import get_tmp_dir
except ImportError:
    def get_tmp_dir(subdir: str = "") -> str:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base, subdir) if subdir else base
        os.makedirs(path, exist_ok=True)
        return path

logger = logging.getLogger(__name__)

_PARQUET_SUBDIR = ".parquet_cache"
_SQL_STRING_OR_IDENT = re.compile(r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")")
_AGG_SQL_MAP = {
    "Mean": "AVG",
    "Sum": "SUM",
    "Count": "COUNT",
    "Min": "MIN",
    "Max": "MAX",
    "Median": "MEDIAN",
}


def _get_parquet_cache_dir() -> str:
    """Return the writable Parquet cache directory (cloud- and Docker-safe)."""
    return get_tmp_dir(_PARQUET_SUBDIR)


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQL column/table identifier for DuckDB."""
    return '"' + str(name).replace('"', '""') + '"'


def _escape_sql_literal(val: str) -> str:
    """Escape a string literal for DuckDB single-quoted paths/patterns."""
    return str(val).replace("'", "''")


@st.cache_resource(show_spinner=False)
def get_duckdb_connection() -> Any:
    """Initialize a single shared DuckDB database instance across all sessions.

    Individual queries obtain lightweight thread-safe cursors via ``con.cursor()``
    and scan immutable Parquet files outside Python's GIL.
    """
    if not HAS_DUCKDB:
        logger.warning("duckdb package is not installed; falling back to Pandas paths.")
        return None

    con = duckdb.connect(database=":memory:", read_only=False)
    try:
        cpu_threads = max(2, min(os.cpu_count() or 4, 8))
        con.execute(f"SET threads TO {cpu_threads}")
        con.execute("SET preserve_insertion_order = false")
    except Exception as exc:
        logger.debug("DuckDB pragma setup note: %s", exc)
    logger.info("Initialized shared DuckDB resource engine.")
    return con


@st.cache_resource(show_spinner=False)
def get_compute_semaphore() -> threading.Semaphore:
    """Return a process-wide Semaphore(2) gating CPU-heavy ML/analysis tasks."""
    return threading.Semaphore(2)


@st.cache_resource(show_spinner=False)
def _get_parquet_write_lock() -> threading.Lock:
    """Return a process-wide lock protecting atomic Parquet creation."""
    return threading.Lock()


def compute_df_hash(df: pd.DataFrame, dataset_name: str = "") -> str:
    """Compute a fast, deterministic 16-char hash for a DataFrame + name."""
    hasher = hashlib.sha256()
    hasher.update(str(dataset_name).encode("utf-8", errors="ignore"))
    hasher.update(f"|{df.shape[0]}x{df.shape[1]}|".encode("utf-8"))
    hasher.update("|".join(f"{c}:{df[c].dtype}" for c in df.columns).encode("utf-8", errors="ignore"))

    if len(df) > 0:
        sample_idx = sorted({0, len(df) // 2, len(df) - 1})
        try:
            sample_csv = df.iloc[sample_idx].to_csv(index=False).encode("utf-8", errors="ignore")
            hasher.update(sample_csv[:8192])
        except Exception:
            pass

    return hasher.hexdigest()[:16]


def ensure_parquet(
    df: pd.DataFrame,
    dataset_name: str = "dataset",
    dataset_hash: str | None = None,
) -> tuple[str | None, str]:
    """Persist a DataFrame to an immutable content-addressed Parquet file.

    Uses atomic temp-file + ``os.replace`` so concurrent Streamlit sessions
    never observe partial writes or overwrite another user's dataset.
    Returns ``(parquet_path_or_none, dataset_hash)``.
    """
    d_hash = dataset_hash or compute_df_hash(df, dataset_name)
    cache_dir = _get_parquet_cache_dir()
    parquet_path = os.path.join(cache_dir, f"{d_hash}.parquet")

    if os.path.exists(parquet_path):
        return parquet_path, d_hash

    lock = _get_parquet_write_lock()
    with lock:
        if os.path.exists(parquet_path):
            return parquet_path, d_hash

        try:
            sanitized = df.copy()
            sanitized.columns = [str(c) for c in sanitized.columns]
            table = pa.Table.from_pandas(sanitized, preserve_index=False)

            fd, tmp_path = tempfile.mkstemp(prefix=f"{d_hash}_", suffix=".parquet.tmp", dir=cache_dir)
            os.close(fd)
            try:
                pq.write_table(table, tmp_path, compression="snappy")
                os.replace(tmp_path, parquet_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            logger.info("Cached dataset '%s' as Parquet: %s", dataset_name, parquet_path)
            return parquet_path, d_hash
        except Exception as exc:
            logger.warning("Could not write Parquet cache for '%s': %s", dataset_name, exc)
            return None, d_hash


def csv_to_parquet_if_missing(csv_path: str, dataset_name: str | None = None) -> str | None:
    """Convert a CSV file on disk to Parquet via DuckDB if not already cached."""
    if not HAS_DUCKDB or not os.path.exists(csv_path):
        return None

    stat = os.stat(csv_path)
    key = f"{os.path.abspath(csv_path)}|{stat.st_size}|{int(stat.st_mtime)}"
    d_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    cache_dir = _get_parquet_cache_dir()
    parquet_path = os.path.join(cache_dir, f"csv_{d_hash}.parquet")

    if os.path.exists(parquet_path):
        return parquet_path

    con = get_duckdb_connection()
    if con is None:
        return None

    lock = _get_parquet_write_lock()
    with lock:
        if os.path.exists(parquet_path):
            return parquet_path

        fd, tmp_path = tempfile.mkstemp(prefix=f"csv_{d_hash}_", suffix=".parquet.tmp", dir=cache_dir)
        os.close(fd)
        cur = con.cursor()
        try:
            escaped_csv = _escape_sql_literal(os.path.abspath(csv_path))
            escaped_tmp = _escape_sql_literal(tmp_path)
            cur.execute(
                f"COPY (SELECT * FROM read_csv_auto('{escaped_csv}', ignore_errors=true)) "
                f"TO '{escaped_tmp}' (FORMAT PARQUET, COMPRESSION SNAPPY)"
            )
            os.replace(tmp_path, parquet_path)
            logger.info("Converted startup CSV '%s' to Parquet: %s", dataset_name or csv_path, parquet_path)
            return parquet_path
        except Exception as exc:
            logger.warning("DuckDB CSV->Parquet conversion failed for %s: %s", csv_path, exc)
            return None
        finally:
            cur.close()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def register_table(
    df: pd.DataFrame,
    table_name: str = "dataset",
    dataset_name: str = "dataset",
) -> tuple[str | None, str]:
    """Ensure the DataFrame has an immutable Parquet backing for DuckDB queries.

    Also registers a namespaced view ``ds_<hash>`` on the shared DuckDB engine
    when DuckDB is installed so simultaneous users never collide on ``dataset``.
    Returns ``(parquet_path_or_none, dataset_hash)``.
    """
    parquet_path, d_hash = ensure_parquet(df, dataset_name=dataset_name)
    con = get_duckdb_connection()
    if con is not None and parquet_path and os.path.exists(parquet_path):
        view_name = f"ds_{d_hash}"
        escaped_pq = _escape_sql_literal(parquet_path)
        lock = _get_parquet_write_lock()
        with lock:
            cur = con.cursor()
            try:
                cur.execute(f"CREATE OR REPLACE VIEW {_quote_ident(view_name)} AS SELECT * FROM read_parquet('{escaped_pq}')")
            except Exception as exc:
                logger.warning("Failed to create DuckDB view %s: %s", view_name, exc)
            finally:
                cur.close()
    return parquet_path, d_hash


def _rewrite_table_ref(sql: str, table_name: str, parquet_path: str) -> str:
    """Replace bare ``table_name`` identifiers outside quotes with ``read_parquet(...)``."""
    escaped_pq = _escape_sql_literal(parquet_path.replace("\\", "/"))
    replacement = f"read_parquet('{escaped_pq}')"
    pattern = re.compile(rf"\b{re.escape(table_name)}\b", flags=re.IGNORECASE)

    parts = _SQL_STRING_OR_IDENT.split(sql)
    for idx in range(0, len(parts), 2):  # even indices are outside quotes
        parts[idx] = pattern.sub(lambda _m: replacement, parts[idx])
    return "".join(parts)


def query(
    sql: str,
    table_name: str = "dataset",
    parquet_path: str | None = None,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Execute a read-only SQL query via DuckDB (with in-memory SQLite fallback).

    Prefers scanning the immutable Parquet file on a thread-safe cursor of the
    shared DuckDB resource; falls back to an isolated ephemeral connection if
    only an in-memory DataFrame is supplied or DuckDB is not yet installed.
    """
    if HAS_DUCKDB:
        if parquet_path and os.path.exists(parquet_path):
            con = get_duckdb_connection()
            if con is not None:
                cur = con.cursor()
                try:
                    rewritten = _rewrite_table_ref(sql, table_name, parquet_path)
                    return cur.execute(rewritten).fetchdf()
                except Exception as exc:
                    logger.warning("DuckDB Parquet query failed: %s | SQL: %s", exc, sql)
                    raise
                finally:
                    cur.close()

        if df is not None:
            ephemeral = duckdb.connect(database=":memory:", read_only=False)
            try:
                ephemeral.register(table_name, df)
                return ephemeral.execute(sql).fetchdf()
            except Exception as exc:
                logger.warning("DuckDB in-memory query failed: %s | SQL: %s", exc, sql)
                raise
            finally:
                ephemeral.close()

    # Fallback when duckdb package is not yet installed: read-only ephemeral SQLite
    source_df = df
    if source_df is None and parquet_path and os.path.exists(parquet_path):
        source_df = pd.read_parquet(parquet_path)

    if source_df is not None:
        sqlite_con = sqlite3.connect(":memory:")
        try:
            source_df.to_sql(table_name, sqlite_con, index=False, if_exists="replace")
            return pd.read_sql_query(sql, sqlite_con)
        except Exception as exc:
            logger.warning("SQLite fallback query failed: %s | SQL: %s", exc, sql)
            raise
        finally:
            sqlite_con.close()

    return pd.DataFrame()


def _safe_sample_value(val: Any) -> Any:
    """Convert any cell into a JSON-safe scalar without nullable masked fillna errors."""
    if val is None or val is pd.NA:
        return "NULL"
    try:
        is_missing = pd.isna(val)
        if isinstance(is_missing, (bool, np.bool_)) and is_missing:
            return "NULL"
    except Exception:
        pass
    if isinstance(val, pd.Timestamp):
        return str(val)
    if hasattr(val, "item") and not isinstance(val, (bytes, bytearray)):
        try:
            val = val.item()
        except Exception:
            return str(val)
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, (str, int, float, bool)):
        return val
    return str(val)


def get_table_schema(df: pd.DataFrame, parquet_path: str | None = None) -> dict[str, Any]:
    """Extract column names, data types, row count, and 3 sample rows for AI SQL generation."""
    columns = [str(c) for c in df.columns]
    dtypes = [str(df[c].dtype) for c in df.columns]

    duckdb_types: list[str] = []
    if HAS_DUCKDB and parquet_path and os.path.exists(parquet_path):
        con = get_duckdb_connection()
        if con is not None:
            cur = con.cursor()
            try:
                escaped = _escape_sql_literal(parquet_path)
                desc = cur.execute(f"DESCRIBE SELECT * FROM read_parquet('{escaped}')").fetchdf()
                if "column_type" in desc.columns:
                    duckdb_types = desc["column_type"].astype(str).tolist()
            except Exception as exc:
                logger.debug("DuckDB schema describe fallback: %s", exc)
            finally:
                cur.close()

    sample_df = df.head(3)
    sample_rows = [
        {str(col): _safe_sample_value(sample_df[col].iloc[row_idx]) for col in sample_df.columns}
        for row_idx in range(len(sample_df))
    ]

    return {
        "columns": columns,
        "dtypes": dtypes,
        "duckdb_types": duckdb_types or dtypes,
        "row_count": int(len(df)),
        "sample_rows": sample_rows,
    }


@st.cache_data(ttl=600, show_spinner=False)
def compute_home_kpis_duckdb(
    parquet_path: str | None,
    dataset_hash: str,
    columns: tuple[str, ...],
    numeric_cols: tuple[str, ...],
    categorical_cols: tuple[str, ...],
    _df_fallback: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute overview KPIs using DuckDB over Parquet (cached across sessions)."""
    if HAS_DUCKDB and parquet_path and os.path.exists(parquet_path) and len(columns) > 0:
        con = get_duckdb_connection()
        if con is not None:
            cur = con.cursor()
            try:
                escaped = _escape_sql_literal(parquet_path)
                non_null_expr = " + ".join(f"COUNT({_quote_ident(c)})" for c in columns)
                row = cur.execute(
                    f"SELECT COUNT(*) AS total_rows, ({non_null_expr}) AS total_non_null "
                    f"FROM read_parquet('{escaped}')"
                ).fetchone()
                total_rows = int(row[0]) if row else 0
                total_non_null = int(row[1]) if row else 0
                total_cells = total_rows * len(columns)
                completeness = (total_non_null / total_cells * 100.0) if total_cells > 0 else 100.0
                return {
                    "rows": total_rows,
                    "columns": len(columns),
                    "numeric": len(numeric_cols),
                    "categorical": len(categorical_cols),
                    "completeness": round(completeness, 1),
                    "missing": int(max(total_cells - total_non_null, 0)),
                }
            except Exception as exc:
                logger.debug("DuckDB home KPI fallback to Pandas: %s", exc)
            finally:
                cur.close()

    if _df_fallback is not None:
        total_cells = _df_fallback.shape[0] * _df_fallback.shape[1]
        missing = int(_df_fallback.isna().sum().sum())
        completeness = ((total_cells - missing) / total_cells * 100.0) if total_cells > 0 else 100.0
        return {
            "rows": int(len(_df_fallback)),
            "columns": int(len(_df_fallback.columns)),
            "numeric": len(numeric_cols),
            "categorical": len(categorical_cols),
            "completeness": round(completeness, 1),
            "missing": missing,
        }

    return {"rows": 0, "columns": len(columns), "numeric": len(numeric_cols), "categorical": len(categorical_cols), "completeness": 100.0, "missing": 0}


@st.cache_data(ttl=600, show_spinner=False)
def compute_numeric_kpis_duckdb(
    parquet_path: str | None,
    dataset_hash: str,
    numeric_cols: tuple[str, ...],
    _df_fallback: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Compute Mean and StdDev for up to 5 numeric KPI cards in one DuckDB scan."""
    target_cols = list(numeric_cols[:5])
    if not target_cols:
        return []

    if HAS_DUCKDB and parquet_path and os.path.exists(parquet_path):
        con = get_duckdb_connection()
        if con is not None:
            cur = con.cursor()
            try:
                escaped = _escape_sql_literal(parquet_path)
                selects = []
                for idx, col in enumerate(target_cols):
                    qcol = _quote_ident(col)
                    selects.append(f"AVG(TRY_CAST({qcol} AS DOUBLE)) AS m_{idx}")
                    selects.append(f"STDDEV_SAMP(TRY_CAST({qcol} AS DOUBLE)) AS s_{idx}")
                row = cur.execute(f"SELECT {', '.join(selects)} FROM read_parquet('{escaped}')").fetchone()
                if row is not None:
                    metrics = []
                    for idx, col in enumerate(target_cols):
                        mean_v = float(row[idx * 2]) if row[idx * 2] is not None else 0.0
                        std_v = float(row[idx * 2 + 1]) if row[idx * 2 + 1] is not None else 0.0
                        metrics.append({"col": col, "mean": mean_v, "std": std_v})
                    return metrics
            except Exception as exc:
                logger.debug("DuckDB numeric KPI fallback: %s", exc)
            finally:
                cur.close()

    if _df_fallback is not None:
        metrics = []
        for col in target_cols:
            s = pd.to_numeric(_df_fallback[col], errors="coerce")
            metrics.append({
                "col": col,
                "mean": float(s.mean()) if s.notna().any() else 0.0,
                "std": float(s.std()) if s.notna().sum() > 1 else 0.0,
            })
        return metrics

    return []


@st.cache_data(ttl=600, show_spinner=False)
def aggregate_for_chart_duckdb(
    parquet_path: str | None,
    dataset_hash: str,
    x_col: str,
    y_col: str,
    agg: str = "Mean",
    color_col: str | None = None,
    _df_fallback: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run GROUP BY chart aggregation multi-threaded in DuckDB over Parquet."""
    sql_fn = _AGG_SQL_MAP.get(agg, "AVG")
    group_cols = [x_col]
    if color_col and color_col != x_col:
        group_cols.append(color_col)

    if HAS_DUCKDB and parquet_path and os.path.exists(parquet_path):
        con = get_duckdb_connection()
        if con is not None:
            cur = con.cursor()
            try:
                escaped = _escape_sql_literal(parquet_path)
                q_groups = ", ".join(_quote_ident(c) for c in group_cols)
                q_y = _quote_ident(y_col)
                agg_expr = f"COUNT({q_y})" if sql_fn == "COUNT" else f"{sql_fn}(TRY_CAST({q_y} AS DOUBLE))"
                sql = (
                    f"SELECT {q_groups}, {agg_expr} AS {q_y} "
                    f"FROM read_parquet('{escaped}') "
                    f"GROUP BY {q_groups} "
                    f"ORDER BY {q_groups} "
                    f"LIMIT 5000"
                )
                return cur.execute(sql).fetchdf()
            except Exception as exc:
                logger.debug("DuckDB chart GROUP BY fallback: %s", exc)
            finally:
                cur.close()

    if _df_fallback is not None:
        agg_map = {"Mean": "mean", "Sum": "sum", "Count": "count", "Min": "min", "Max": "max", "Median": "median"}
        agg_func = agg_map.get(agg, "mean")
        try:
            return _df_fallback.groupby(group_cols, observed=True)[y_col].agg(agg_func).reset_index()
        except Exception:
            return _df_fallback

    return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def filter_parquet_duckdb(
    parquet_path: str | None,
    dataset_hash: str,
    numeric_filters: tuple[tuple[str, float, float], ...] = (),
    categorical_filters: tuple[tuple[str, tuple[str, ...]], ...] = (),
    text_filters: tuple[tuple[str, str], ...] = (),
    global_search: str = "",
    all_columns: tuple[str, ...] = (),
    _df_fallback: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter dataset via parameterized DuckDB SQL against Parquet (outside Python's GIL)."""
    if HAS_DUCKDB and parquet_path and os.path.exists(parquet_path):
        con = get_duckdb_connection()
        if con is not None:
            cur = con.cursor()
            try:
                escaped = _escape_sql_literal(parquet_path)
                clauses: list[str] = []
                params: list[Any] = []

                for col, low, high in numeric_filters:
                    qcol = _quote_ident(col)
                    clauses.append(f"(TRY_CAST({qcol} AS DOUBLE) >= ? AND TRY_CAST({qcol} AS DOUBLE) <= ?)")
                    params.extend([float(low), float(high)])

                for col, allowed in categorical_filters:
                    qcol = _quote_ident(col)
                    if not allowed:
                        clauses.append("1 = 0")
                    else:
                        placeholders = ", ".join("?" for _ in allowed)
                        clauses.append(f"CAST({qcol} AS VARCHAR) IN ({placeholders})")
                        params.extend([str(v) for v in allowed])

                for col, pattern in text_filters:
                    if pattern:
                        qcol = _quote_ident(col)
                        clauses.append(f"LOWER(CAST({qcol} AS VARCHAR)) LIKE ?")
                        params.append(f"%{pattern.lower()}%")

                if global_search and all_columns:
                    or_terms = []
                    like_pat = f"%{global_search.lower()}%"
                    for col in all_columns:
                        or_terms.append(f"LOWER(COALESCE(CAST({_quote_ident(col)} AS VARCHAR), '')) LIKE ?")
                        params.append(like_pat)
                    clauses.append("(" + " OR ".join(or_terms) + ")")

                where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
                sql = f"SELECT * FROM read_parquet('{escaped}'){where_sql}"
                return cur.execute(sql, params).fetchdf()
            except Exception as exc:
                logger.warning("DuckDB filter fallback to Pandas: %s", exc)
            finally:
                cur.close()

    # Pandas fallback
    if _df_fallback is None:
        return pd.DataFrame()

    filtered = _df_fallback
    for col, low, high in numeric_filters:
        filtered = filtered[(filtered[col] >= low) & (filtered[col] <= high)]
    for col, allowed in categorical_filters:
        filtered = filtered[filtered[col].astype(str).isin(allowed)]
    for col, pattern in text_filters:
        if pattern:
            filtered = filtered[filtered[col].astype(str).str.contains(pattern, case=False, na=False)]
    if global_search:
        mask = filtered.astype(str).apply(lambda x: x.str.contains(global_search, case=False, na=False)).any(axis=1)
        filtered = filtered[mask]
    return filtered
