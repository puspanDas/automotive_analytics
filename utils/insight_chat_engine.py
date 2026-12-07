"""
insight_chat_engine.py — Zero-LLM Algorithmic Chat & Insight Discovery Engine.

Provides a fast (< 50 ms), 0-GPU-VRAM conversational analytics engine powered by:
- TF-IDF + keyword intent classification (scikit-learn, ~2 MB RAM)
- Automotive synonym & fuzzy slot extraction (metric, group-by, filter values, top-N)
- DuckDB + Parquet SQL execution (multi-threaded outside Python's GIL)
- Decision-Tree rule extraction ("What drives X?")
- One-way ANOVA effect-size ranking ("What stands out?")
- Breeze AI anomaly & correlation discovery + auto-themed Plotly charts
"""

from __future__ import annotations

import logging
import re
from difflib import get_close_matches
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from utils.automotive import COLUMN_PATTERNS, _FIELD_ALIASES
from utils.breeze_engine import (
    detect_anomalies,
    find_correlations,
    generate_insights,
    generate_summary,
)
from utils.chart_builder import _apply_theme, _build_chart_colors, _get_theme_colors
from utils.duckdb_engine import compute_df_hash, get_compute_semaphore, query

logger = logging.getLogger(__name__)

_AGG_WORDS: dict[str, tuple[str, str]] = {
    "average": ("AVG", "average"),
    "avg": ("AVG", "average"),
    "mean": ("AVG", "average"),
    "total": ("SUM", "total"),
    "sum": ("SUM", "total"),
    "count": ("COUNT", "count"),
    "how many": ("COUNT", "count"),
    "number of": ("COUNT", "count"),
    "minimum": ("MIN", "minimum"),
    "min": ("MIN", "minimum"),
    "lowest": ("MIN", "minimum"),
    "smallest": ("MIN", "minimum"),
    "worst": ("MIN", "lowest"),
    "maximum": ("MAX", "maximum"),
    "max": ("MAX", "maximum"),
    "highest": ("MAX", "highest"),
    "largest": ("MAX", "highest"),
    "best": ("MAX", "highest"),
    "median": ("MEDIAN", "median"),
}

_INTENT_EXEMPLARS: dict[str, list[str]] = {
    "summary": [
        "summarize this dataset",
        "give me an overview of the data",
        "how many rows and columns",
        "what is in this dataset",
        "data quality and missing values",
    ],
    "standout": [
        "what stands out in this data",
        "show key insights and interesting differences",
        "find hidden patterns across categories",
        "which groups differ the most",
        "tell me something interesting",
    ],
    "drivers": [
        "what drives battery health",
        "what factors affect range",
        "why is repair cost high",
        "what causes low battery health",
        "feature importance and predictors for",
    ],
    "anomalies": [
        "find anomalies and outliers",
        "show unusual or abnormal vehicles",
        "detect extreme values",
        "which rows are outliers",
    ],
    "correlations": [
        "what correlates with speed",
        "find relationships between numeric columns",
        "correlation matrix and strong pairs",
        "is mileage related to battery health",
    ],
    "trend": [
        "show trend over time",
        "how did emissions change by date",
        "monthly or yearly trend",
        "time series trajectory",
    ],
    "distribution": [
        "distribution of range",
        "histogram and spread of speed",
        "show quartiles and median of cost",
    ],
    "top_bottom": [
        "top 10 highest range vehicles",
        "bottom 5 lowest battery health",
        "worst performing models",
        "best mileage vehicles",
        "highest repair cost incidents",
    ],
    "group_agg": [
        "average battery health by model",
        "total repair cost per manufacturer",
        "count vehicles by fuel type",
        "compare co2 emissions across vehicle type",
        "mean speed grouped by drive condition",
    ],
    "filter_lookup": [
        "show rows where battery health below 80",
        "filter tesla vehicles",
        "list critical severity recalls",
        "vehicles with mileage above 50000",
    ],
}


def _quote_ident(col: str) -> str:
    return '"' + str(col).replace('"', '""') + '"'


def _escape_literal(val: str) -> str:
    return str(val).replace("'", "''")


@st.cache_resource(show_spinner=False)
def _get_intent_classifier() -> tuple[TfidfVectorizer, np.ndarray, list[str]]:
    """Fit a tiny in-memory TF-IDF intent matrix (~20 ms, <2 MB RAM, 0 VRAM)."""
    corpus: list[str] = []
    labels: list[str] = []
    for intent, examples in _INTENT_EXEMPLARS.items():
        for ex in examples:
            corpus.append(ex)
            labels.append(intent)
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    mat = vec.fit_transform(corpus)
    return vec, mat, labels


@st.cache_data(ttl=600, show_spinner=False)
def _build_dataset_index(df_hash: str, _df: pd.DataFrame) -> dict[str, Any]:
    """Index numeric/categorical/date columns and distinct categorical values for slot matching."""
    numeric_cols = [
        c for c in _df.columns
        if pd.api.types.is_numeric_dtype(_df[c]) and not pd.api.types.is_bool_dtype(_df[c])
    ]
    date_cols: list[str] = []
    cat_cols: list[str] = []

    for c in _df.columns:
        if pd.api.types.is_datetime64_any_dtype(_df[c]):
            date_cols.append(c)
        elif c not in numeric_cols:
            if any(tok in str(c).lower() for tok in ("date", "time", "timestamp")):
                sample = _df[c].dropna().astype(str).head(10)
                if len(sample) > 0 and pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() >= 0.8:
                    date_cols.append(c)
                    continue
            cat_cols.append(c)

    # Map distinct category values (for low/medium-cardinality columns) -> (col, original_val)
    value_lookup: list[tuple[str, str, str]] = []
    for c in cat_cols:
        nunique = _df[c].nunique(dropna=True)
        if 1 < nunique <= 60:
            for val in _df[c].dropna().astype(str).unique():
                v_clean = val.strip()
                if len(v_clean) >= 2:
                    value_lookup.append((v_clean.lower(), c, v_clean))
    # Sort longest value first so 'Tesla Model 3' matches before 'Tesla'
    value_lookup.sort(key=lambda x: len(x[0]), reverse=True)

    # Build synonym -> actual column map
    alias_to_col: dict[str, str] = {}
    cols_norm = {str(c).lower().replace("_", " "): str(c) for c in _df.columns}
    for col in _df.columns:
        c_str = str(col)
        c_low = c_str.lower()
        alias_to_col[c_low] = c_str
        alias_to_col[c_low.replace("_", " ")] = c_str

    for canonical, patterns in COLUMN_PATTERNS.items():
        matched_col = None
        for orig_norm, orig_col in cols_norm.items():
            snake = orig_norm.replace(" ", "_")
            if snake in patterns or any(p in snake for p in patterns):
                matched_col = orig_col
                break
        if matched_col:
            alias_to_col.setdefault(canonical.replace("_", " "), matched_col)
            for alias in _FIELD_ALIASES.get(canonical, []):
                alias_to_col.setdefault(alias.lower(), matched_col)

    return {
        "columns": [str(c) for c in _df.columns],
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "date_cols": date_cols,
        "value_lookup": value_lookup,
        "alias_to_col": alias_to_col,
    }


def _extract_mentioned_columns(prompt: str, index: dict[str, Any]) -> list[str]:
    """Resolve column names mentioned explicitly or via automotive synonyms."""
    p_low = re.sub(r"[_/]+", " ", prompt.lower())
    found: list[tuple[int, str]] = []
    seen: set[str] = set()

    # Sort aliases longest-first to prefer specific phrases like 'battery health' over 'battery'
    for alias in sorted(index["alias_to_col"].keys(), key=len, reverse=True):
        if len(alias) < 2:
            continue
        match = re.search(rf"\b{re.escape(alias)}\b", p_low)
        if match:
            col = index["alias_to_col"][alias]
            if col not in seen:
                seen.add(col)
                found.append((match.start(), col))

    # Fuzzy fallback against individual prompt tokens if nothing matched directly
    if not found:
        tokens = [t for t in re.findall(r"[a-z0-9]{3,}", p_low) if t not in _AGG_WORDS]
        norm_cols = {c.lower().replace("_", " "): c for c in index["columns"]}
        for tok in tokens:
            matches = get_close_matches(tok, list(norm_cols.keys()), n=1, cutoff=0.72)
            if matches:
                col = norm_cols[matches[0]]
                if col not in seen:
                    seen.add(col)
                    found.append((p_low.find(tok), col))

    found.sort(key=lambda x: x[0])
    return [c for _, c in found]


def _extract_value_filters(prompt: str, index: dict[str, Any]) -> list[tuple[str, str]]:
    """Detect categorical values mentioned in the prompt (e.g. 'Tesla', 'Cold', 'Critical')."""
    p_low = prompt.lower()
    filters: list[tuple[str, str]] = []
    used_cols: set[str] = set()
    for val_low, col, orig_val in index["value_lookup"]:
        if col in used_cols:
            continue
        if re.search(rf"\b{re.escape(val_low)}\b", p_low):
            filters.append((col, orig_val))
            used_cols.add(col)
    return filters


def _extract_numeric_condition(
    prompt: str,
    mentioned_cols: list[str],
    numeric_cols: list[str],
) -> tuple[str, str, float] | None:
    """Parse numeric conditions like 'below 80', 'above 50000', '> 100', '<= 20'."""
    patterns = [
        (r"(?:below|under|less than|<)\s*(-?\d+(?:\.\d+)?)", "<"),
        (r"(?:at most|<=)\s*(-?\d+(?:\.\d+)?)", "<="),
        (r"(?:above|over|greater than|more than|>)\s*(-?\d+(?:\.\d+)?)", ">"),
        (r"(?:at least|>=)\s*(-?\d+(?:\.\d+)?)", ">="),
    ]
    p_low = prompt.lower()
    for pat, op in patterns:
        m = re.search(pat, p_low)
        if m:
            num_val = float(m.group(1))
            target_num = next((c for c in mentioned_cols if c in numeric_cols), None)
            if target_num is None and numeric_cols:
                target_num = numeric_cols[0]
            if target_num:
                return (target_num, op, num_val)
    return None


def _classify_intent(
    prompt: str,
    mentioned_cols: list[str],
    filters: list[tuple[str, str]],
    num_cond: tuple[str, str, float] | None,
    index: dict[str, Any],
) -> str:
    """Combine high-precision keyword rules with TF-IDF cosine similarity."""
    p_low = prompt.lower()

    if any(w in p_low for w in ("anomal", "outlier", "unusual", "abnormal", "weird", "spike")):
        return "anomalies"
    if any(w in p_low for w in ("correlat", "relationship", "related to", "vs ", "versus")):
        return "correlations"
    if any(w in p_low for w in ("what drives", "driver", "cause", "causes", "why is", "why are", "predict", "factor", "affect", "impact", "influence")):
        return "drivers"
    if any(w in p_low for w in ("stand out", "stands out", "interesting", "hidden pattern", "key insight", "insights", "differs most")):
        return "standout"
    if any(w in p_low for w in ("summar", "overview", "describe data", "about this data", "how many rows")):
        return "summary"
    if any(w in p_low for w in ("trend", "over time", "by date", "by month", "by year", "timeline")) and (index["date_cols"] or any("year" in c.lower() for c in index["columns"])):
        return "trend"
    if any(w in p_low for w in ("distribution", "histogram", "spread", "quartile")):
        return "distribution"

    has_group_cue = any(w in p_low for w in (" by ", " per ", " across ", " each ", " grouped ", " compare "))
    has_top_cue = bool(re.search(r"\b(top|bottom|highest|lowest|worst|best|most|least)\b", p_low))
    has_agg_cue = any(w in p_low for w in _AGG_WORDS)

    cat_mentioned = [c for c in mentioned_cols if c in index["cat_cols"]]
    num_mentioned = [c for c in mentioned_cols if c in index["numeric_cols"]]
    has_explicit_top_n = bool(re.search(r"\b(top|bottom|first|last)\s+\d+\b", p_low))

    if has_explicit_top_n or (has_top_cue and not cat_mentioned):
        return "top_bottom"
    if has_group_cue and (cat_mentioned or index["cat_cols"]):
        return "group_agg"
    if num_cond is not None or (filters and not has_agg_cue and not has_top_cue):
        return "filter_lookup"
    if has_top_cue:
        return "top_bottom"
    if has_agg_cue and (num_mentioned or cat_mentioned):
        return "group_agg"

    vec, mat, labels = _get_intent_classifier()
    q_vec = vec.transform([prompt])
    sims = cosine_similarity(q_vec, mat).ravel()
    best_idx = int(np.argmax(sims))
    if sims[best_idx] >= 0.15:
        return labels[best_idx]

    if cat_mentioned and num_mentioned:
        return "group_agg"
    if num_mentioned:
        return "top_bottom"
    return "standout"


def _build_where_sql(
    filters: list[tuple[str, str]],
    num_cond: tuple[str, str, float] | None,
) -> tuple[str, str]:
    """Build safe DuckDB WHERE clause and human-readable filter description."""
    clauses: list[str] = []
    desc_parts: list[str] = []
    for col, val in filters:
        clauses.append(f"LOWER(CAST({_quote_ident(col)} AS VARCHAR)) = LOWER('{_escape_literal(val)}')")
        desc_parts.append(f"`{col} = {val}`")
    if num_cond is not None:
        col, op, num_val = num_cond
        clauses.append(f"TRY_CAST({_quote_ident(col)} AS DOUBLE) {op} {num_val}")
        desc_parts.append(f"`{col} {op} {num_val:g}`")
    where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, ", ".join(desc_parts)


def _mine_decision_tree_drivers(df: pd.DataFrame, target_col: str) -> tuple[list[dict[str, Any]], list[str], go.Figure | None]:
    """Fit a shallow DecisionTree (depth=3) to extract human-readable rules & feature importance."""
    with get_compute_semaphore():
        work = df.dropna(subset=[target_col]).copy()
        if len(work) < 15:
            return [], ["Not enough non-null rows to extract drivers (need at least 15)."], None
        if len(work) > 30_000:
            work = work.sample(n=30_000, random_state=42)

        y = work[target_col]
        X = work.drop(columns=[target_col])
        num_feats = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        cat_feats = [c for c in X.columns if c not in num_feats and 2 <= X[c].nunique(dropna=True) <= 20]

        X_num = pd.DataFrame(index=X.index)
        for c in num_feats:
            num_series = pd.to_numeric(X[c], errors="coerce").astype("float64")
            med = num_series.median()
            X_num[c] = num_series.fillna(0.0 if pd.isna(med) else float(med))

        if cat_feats:
            cat_frame = pd.DataFrame(
                {c: X[c].astype(object).where(X[c].notna(), "Missing").astype(str) for c in cat_feats},
                index=X.index,
            )
            X_cat = pd.get_dummies(cat_frame, drop_first=False)
            X_enc = pd.concat([X_num, X_cat], axis=1)
        else:
            X_enc = X_num

        if X_enc.shape[1] == 0:
            return [], ["No usable numeric or categorical features found to explain this target."], None

        is_clf = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 8
        if is_clf and not pd.api.types.is_numeric_dtype(y):
            y_vals, _ = pd.factorize(y)
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(5, len(work) // 25), random_state=42)
            tree.fit(X_enc, y_vals)
        else:
            y_num = pd.to_numeric(y, errors="coerce")
            valid_mask = y_num.notna()
            X_enc, y_num = X_enc.loc[valid_mask], y_num.loc[valid_mask]
            tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(5, len(work) // 25), random_state=42)
            tree.fit(X_enc, y_num)

        # Aggregate encoded importances back to original column names
        orig_imps: dict[str, float] = {}
        for fname, imp in zip(X_enc.columns, tree.feature_importances_):
            orig = fname
            for cf in cat_feats:
                if fname.startswith(f"{cf}_"):
                    orig = cf
                    break
            orig_imps[orig] = orig_imps.get(orig, 0.0) + float(imp)

        sorted_imps = sorted(orig_imps.items(), key=lambda x: x[1], reverse=True)
        imp_rows = [{"Feature": f, "Importance_Pct": round(v * 100, 1)} for f, v in sorted_imps if v > 0.005][:10]

        # Extract leaf rules from the fitted shallow tree
        rules: list[str] = []
        t = tree.tree_
        feat_names = list(X_enc.columns)

        def _walk(node: int, path: list[str]) -> None:
            if t.feature[node] != -2:
                name = feat_names[t.feature[node]]
                thresh = t.threshold[node]
                _walk(t.children_left[node], path + [f"`{name} <= {thresh:.2f}`"])
                _walk(t.children_right[node], path + [f"`{name} > {thresh:.2f}`"])
            else:
                n_samples = int(t.n_node_samples[node])
                if not is_clf:
                    pred_val = float(t.value[node][0][0])
                    rules.append((n_samples, pred_val, " AND ".join(path) if path else "All rows"))

        if not is_clf:
            _walk(0, [])
            rules.sort(key=lambda r: r[1])
            rule_texts = []
            if rules:
                low_n, low_v, low_cond = rules[0]
                high_n, high_v, high_cond = rules[-1]
                rule_texts.append(f"Lowest `{target_col}` (**{low_v:,.2f}** avg, {low_n} rows): when {low_cond}")
                rule_texts.append(f"Highest `{target_col}` (**{high_v:,.2f}** avg, {high_n} rows): when {high_cond}")
        else:
            rule_texts = [f"Top split feature: **{imp_rows[0]['Feature']}** ({imp_rows[0]['Importance_Pct']}% importance)"] if imp_rows else []

        fig = None
        if imp_rows:
            tc = _get_theme_colors()
            imp_df = pd.DataFrame(imp_rows)
            fig = px.bar(
                imp_df,
                x="Importance_Pct",
                y="Feature",
                orientation="h",
                title=f"Top Predictive Drivers of {target_col}",
                color_discrete_sequence=[tc["primary"]],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Importance (%)")
            fig = _apply_theme(fig, height=380)

        return imp_rows, rule_texts, fig


@st.cache_data(ttl=600, show_spinner=False)
def _mine_standout_effects(
    df_hash: str,
    _df: pd.DataFrame,
    cat_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Rank (categorical, numeric) pairs by ANOVA effect size (eta-squared) to surface strongest gaps."""
    with get_compute_semaphore():
        findings: list[dict[str, Any]] = []
        for cat in cat_cols[:10]:
            nunique = _df[cat].nunique(dropna=True)
            if not (2 <= nunique <= 20):
                continue
            for num in numeric_cols[:10]:
                sub = _df[[cat, num]].dropna()
                if len(sub) < 15:
                    continue
                groups = [grp[num].values for _, grp in sub.groupby(cat, observed=True) if len(grp) >= 2]
                if len(groups) < 2:
                    continue
                try:
                    f_stat, p_val = stats.f_oneway(*groups)
                    if np.isnan(f_stat) or np.isnan(p_val) or p_val >= 0.05:
                        continue
                    means = sub.groupby(cat, observed=True)[num].mean()
                    best_cat = str(means.idxmax())
                    worst_cat = str(means.idxmin())
                    spread = float(means.max() - means.min())
                    findings.append({
                        "Category": cat,
                        "Metric": num,
                        "Highest_Group": f"{best_cat} ({means.max():,.2f})",
                        "Lowest_Group": f"{worst_cat} ({means.min():,.2f})",
                        "Spread": round(spread, 2),
                        "F_Stat": round(float(f_stat), 2),
                        "p_value": round(float(p_val), 5),
                        "_best_raw": (best_cat, float(means.max())),
                        "_worst_raw": (worst_cat, float(means.min())),
                    })
                except Exception:
                    continue
        findings.sort(key=lambda x: x["F_Stat"], reverse=True)
        return findings[:10]


def generate_starter_questions(df: pd.DataFrame) -> list[str]:
    """Generate 6 dataset-aware one-click question chips from the active columns."""
    if df is None or df.empty:
        return []
    index = _build_dataset_index(compute_df_hash(df), df)
    nums = index["numeric_cols"]
    cats = index["cat_cols"]
    dates = index["date_cols"]

    questions = ["What stands out in this dataset?", "Find anomalies and outliers"]
    if nums and cats:
        questions.append(f"Average {nums[0]} by {cats[0]}")
    if nums:
        questions.append(f"What drives {nums[0]}?")
        questions.append(f"Top 10 by {nums[0]}")
    if len(nums) >= 2:
        questions.append(f"What correlates with {nums[0]}?")
    elif dates and nums:
        questions.append(f"Trend of {nums[0]} over {dates[0]}")
    else:
        questions.append("Summarize this dataset")
    return questions[:6]


def answer_question(
    prompt: str,
    df: pd.DataFrame,
    parquet_path: str | None = None,
    dataset_name: str = "dataset",
) -> dict[str, Any]:
    """Answer a natural-language data question algorithmically (0 LLM / 0 VRAM)."""
    d_hash = compute_df_hash(df, dataset_name)
    index = _build_dataset_index(d_hash, df)
    mentioned = _extract_mentioned_columns(prompt, index)
    filters = _extract_value_filters(prompt, index)
    num_cond = _extract_numeric_condition(prompt, mentioned, index["numeric_cols"])
    intent = _classify_intent(prompt, mentioned, filters, num_cond, index)

    p_low = prompt.lower()
    colors = _build_chart_colors()
    tc = _get_theme_colors()

    # ── 1. Summary ──
    if intent == "summary":
        lines = generate_summary(df)
        insights = generate_insights(df)
        answer = "\n".join(lines[:10])
        if insights:
            answer += "\n\n**Notable Signals:**\n" + "\n".join(f"- {ins['icon']} {ins['title']} — {ins['detail']}" for ins in insights[:4])
        return {
            "intent": "summary",
            "answer": answer,
            "sql": None,
            "dataframe": df.describe(include="all").T.reset_index().rename(columns={"index": "Column"}).head(50),
            "figure": None,
            "follow_ups": generate_starter_questions(df)[:3],
        }

    # ── 2. Standout / Auto-Insights ──
    if intent == "standout":
        findings = _mine_standout_effects(d_hash, df, tuple(index["cat_cols"]), tuple(index["numeric_cols"]))
        if findings:
            top = findings[0]
            bullets = [
                f"- **{f['Metric']}** varies strongly by **{f['Category']}** (`F={f['F_Stat']}`, `p={f['p_value']}`): highest in **{f['Highest_Group']}**, lowest in **{f['Lowest_Group']}**."
                for f in findings[:4]
            ]
            answer = "**Top Statistically Significant Differences Found (One-Way ANOVA):**\n" + "\n".join(bullets)
            clean_table = pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("_")} for f in findings])
            # Chart the #1 finding via DuckDB
            cat_c, met_c = top["Category"], top["Metric"]
            sql = f"SELECT {_quote_ident(cat_c)}, AVG(TRY_CAST({_quote_ident(met_c)} AS DOUBLE)) AS {_quote_ident(f'avg_{met_c}')} FROM dataset GROUP BY {_quote_ident(cat_c)} ORDER BY 2 DESC LIMIT 25"
            plot_df = query(sql, table_name="dataset", parquet_path=parquet_path, df=df)
            fig = px.bar(plot_df, x=cat_c, y=plot_df.columns[1], color=cat_c, title=f"Standout Pattern: Average {met_c} by {cat_c}", color_discrete_sequence=colors)
            return {
                "intent": "standout",
                "answer": answer,
                "sql": sql,
                "dataframe": clean_table,
                "figure": _apply_theme(fig, height=390),
                "follow_ups": [f"What drives {met_c}?", f"Average {met_c} by {cat_c}", "Find anomalies and outliers"],
            }
        # Fallback if dataset has no categorical groups
        return answer_question("correlations", df, parquet_path=parquet_path, dataset_name=dataset_name)

    # ── 3. Drivers (Decision Tree Rules + Feature Importance) ──
    if intent == "drivers":
        target = next((c for c in mentioned if c in index["numeric_cols"]), None)
        if target is None:
            target = mentioned[0] if mentioned else (index["numeric_cols"][0] if index["numeric_cols"] else None)
        if not target:
            return {"intent": "drivers", "answer": "No suitable target column found for driver analysis.", "sql": None, "dataframe": None, "figure": None, "follow_ups": []}

        imp_rows, rule_texts, fig = _mine_decision_tree_drivers(df, target)
        bullets = []
        if imp_rows:
            top3 = ", ".join(f"**{r['Feature']}** ({r['Importance_Pct']}%)" for r in imp_rows[:3])
            bullets.append(f"🎯 **Top drivers of `{target}`:** {top3}")
        for rt in rule_texts:
            bullets.append(f"- {rt}")
        return {
            "intent": "drivers",
            "answer": "\n".join(bullets) or f"Could not extract strong rules for `{target}`.",
            "sql": None,
            "dataframe": pd.DataFrame(imp_rows) if imp_rows else None,
            "figure": fig,
            "follow_ups": [f"Top 10 by {target}", f"Distribution of {target}", f"What correlates with {target}?"],
        }

    # ── 4. Anomalies ──
    if intent == "anomalies":
        anom = detect_anomalies(df, is_automotive_data=True)
        mask = anom.get("anomaly_mask")
        details = anom.get("details", [])
        anom_df = df.iloc[:len(mask)][mask].head(200) if mask is not None and len(df) == len(mask) else pd.DataFrame(details)
        det_df = pd.DataFrame(details) if details else anom_df
        fig = None
        if details:
            fig = px.bar(det_df.head(10), x="column", y="outlier_count", color="outlier_count", title="Outlier Counts by Column (|z| > 3)", color_continuous_scale="YlOrRd")
            fig = _apply_theme(fig, height=380)
        return {
            "intent": "anomalies",
            "answer": "\n".join(anom.get("narrative", ["No anomalies found."])),
            "sql": None,
            "dataframe": det_df if not det_df.empty else anom_df,
            "figure": fig,
            "follow_ups": ["What stands out in this dataset?", "Summarize this dataset"],
        }

    # ── 5. Correlations ──
    if intent == "correlations":
        corr = find_correlations(df, threshold=0.3)
        pairs = corr.get("strong_pairs", [])
        target_num = next((c for c in mentioned if c in index["numeric_cols"]), None)
        if target_num and pairs:
            filtered_pairs = [p for p in pairs if target_num in (p["col1"], p["col2"])]
            if filtered_pairs:
                pairs = filtered_pairs
        answer = "\n".join(corr.get("narrative", []))
        fig = None
        if pairs:
            p0 = pairs[0]
            sample = df[[p0["col1"], p0["col2"]]].dropna().head(1500)
            fig = px.scatter(sample, x=p0["col1"], y=p0["col2"], title=f"{p0['col1']} vs {p0['col2']} (r = {p0['correlation']:.2f})", opacity=0.65, color_discrete_sequence=[tc["primary"]])
            fig = _apply_theme(fig, height=380)
        return {
            "intent": "correlations",
            "answer": answer,
            "sql": None,
            "dataframe": pd.DataFrame(pairs) if pairs else None,
            "figure": fig,
            "follow_ups": [f"What drives {pairs[0]['col1']}?" if pairs else "What stands out in this dataset?"],
        }

    # ── 6. Trend over Time ──
    if intent == "trend":
        date_col = next((c for c in mentioned if c in index["date_cols"]), None) or (index["date_cols"][0] if index["date_cols"] else None)
        met_col = next((c for c in mentioned if c in index["numeric_cols"]), None) or (index["numeric_cols"][0] if index["numeric_cols"] else None)
        if date_col and met_col:
            where_sql, where_desc = _build_where_sql(filters, num_cond)
            sql = (
                f"SELECT {_quote_ident(date_col)} AS period, "
                f"AVG(TRY_CAST({_quote_ident(met_col)} AS DOUBLE)) AS {_quote_ident(f'avg_{met_col}')}, "
                f"COUNT(*) AS rows "
                f"FROM dataset{where_sql} "
                f"GROUP BY 1 ORDER BY 1 LIMIT 500"
            )
            res = query(sql, table_name="dataset", parquet_path=parquet_path, df=df)
            fig = px.line(res, x="period", y=res.columns[1], markers=True, title=f"Trend of {met_col} over {date_col}", color_discrete_sequence=[tc["primary"]])
            return {
                "intent": "trend",
                "answer": f"Computed time trend for **{met_col}** across **{len(res)}** periods of `{date_col}`" + (f" (filtered by {where_desc})" if where_desc else "."),
                "sql": sql,
                "dataframe": res,
                "figure": _apply_theme(fig, height=390),
                "follow_ups": [f"What drives {met_col}?", f"Distribution of {met_col}"],
            }

    # ── 7. Distribution ──
    if intent == "distribution":
        met_col = next((c for c in mentioned if c in index["numeric_cols"]), None) or (index["numeric_cols"][0] if index["numeric_cols"] else None)
        if met_col:
            s = pd.to_numeric(df[met_col], errors="coerce").dropna()
            answer = (
                f"📊 **Distribution of `{met_col}`**: mean = **{s.mean():,.2f}**, median = **{s.median():,.2f}**, "
                f"std = **{s.std():,.2f}**, range = **[{s.min():,.2f}, {s.max():,.2f}]**."
            )
            fig = px.histogram(df.dropna(subset=[met_col]), x=met_col, nbins=30, title=f"Distribution of {met_col}", color_discrete_sequence=[tc["primary"]], opacity=0.85)
            return {
                "intent": "distribution",
                "answer": answer,
                "sql": None,
                "dataframe": s.describe().to_frame(name=met_col).reset_index().rename(columns={"index": "Statistic"}),
                "figure": _apply_theme(fig, height=380),
                "follow_ups": [f"Top 10 by {met_col}", f"What drives {met_col}?"],
            }

    # ── 8. Filter Lookup ──
    if intent == "filter_lookup" and (filters or num_cond is not None):
        where_sql, where_desc = _build_where_sql(filters, num_cond)
        sql = f"SELECT * FROM dataset{where_sql} LIMIT 500"
        res = query(sql, table_name="dataset", parquet_path=parquet_path, df=df)
        count_sql = f"SELECT COUNT(*) AS match_count FROM dataset{where_sql}"
        cnt_df = query(count_sql, table_name="dataset", parquet_path=parquet_path, df=df)
        total_matches = int(cnt_df.iloc[0, 0]) if not cnt_df.empty else len(res)
        return {
            "intent": "filter_lookup",
            "answer": f"🔎 Found **{total_matches:,}** matching rows for {where_desc} (showing up to 500).",
            "sql": sql,
            "dataframe": res,
            "figure": None,
            "follow_ups": ["Summarize this dataset", "What stands out in this dataset?"],
        }

    # ── 9. Top / Bottom N ──
    if intent == "top_bottom":
        m_n = re.search(r"\b(?:top|bottom|first|last)\s+(\d+)\b", p_low)
        limit_n = min(max(int(m_n.group(1)), 1), 100) if m_n else 10
        ascending = any(w in p_low for w in ("bottom", "lowest", "worst", "min", "smallest", "least"))
        order_dir = "ASC" if ascending else "DESC"

        met_col = next((c for c in mentioned if c in index["numeric_cols"]), None) or (index["numeric_cols"][0] if index["numeric_cols"] else None)
        cat_col = next((c for c in mentioned if c in index["cat_cols"]), None)
        where_sql, where_desc = _build_where_sql(filters, num_cond)

        if met_col and cat_col:
            sql = (
                f"SELECT {_quote_ident(cat_col)}, AVG(TRY_CAST({_quote_ident(met_col)} AS DOUBLE)) AS {_quote_ident(f'avg_{met_col}')}, COUNT(*) AS rows "
                f"FROM dataset{where_sql} GROUP BY {_quote_ident(cat_col)} ORDER BY 2 {order_dir} LIMIT {limit_n}"
            )
            res = query(sql, table_name="dataset", parquet_path=parquet_path, df=df)
            fig = px.bar(res, x=cat_col, y=res.columns[1], color=cat_col, title=f"{'Lowest' if ascending else 'Top'} {limit_n} {cat_col} by {met_col}", color_discrete_sequence=colors)
            lead = f"**{res.iloc[0, 0]}** ({res.iloc[0, 1]:,.2f})" if not res.empty else "N/A"
            return {
                "intent": "top_bottom",
                "answer": f"🏆 {'Lowest' if ascending else 'Top'} {limit_n} `{cat_col}` by average `{met_col}` — #1 is {lead}.",
                "sql": sql,
                "dataframe": res,
                "figure": _apply_theme(fig, height=390),
                "follow_ups": [f"What drives {met_col}?", "What stands out in this dataset?"],
            }

        if met_col:
            sql = f"SELECT * FROM dataset{where_sql} ORDER BY TRY_CAST({_quote_ident(met_col)} AS DOUBLE) {order_dir} NULLS LAST LIMIT {limit_n}"
            res = query(sql, table_name="dataset", parquet_path=parquet_path, df=df)
            label_col = index["cat_cols"][0] if index["cat_cols"] else res.columns[0]
            fig = px.bar(res.head(20), x=label_col, y=met_col, title=f"{'Lowest' if ascending else 'Top'} {limit_n} rows by {met_col}", color_discrete_sequence=[tc["primary"]]) if label_col != met_col else None
            return {
                "intent": "top_bottom",
                "answer": f"📋 Showing {'lowest' if ascending else 'top'} **{len(res)}** rows sorted by `{met_col}`" + (f" ({where_desc})" if where_desc else "."),
                "sql": sql,
                "dataframe": res,
                "figure": _apply_theme(fig, height=380) if fig else None,
                "follow_ups": [f"Distribution of {met_col}", f"What drives {met_col}?"],
            }

    # ── 10. Group Aggregation (Default Analytical Workhorse) ──
    sql_fn, agg_label = ("AVG", "average")
    for kw, fn_pair in _AGG_WORDS.items():
        if re.search(rf"\b{re.escape(kw)}\b", p_low):
            sql_fn, agg_label = fn_pair
            break

    cat_col = next((c for c in mentioned if c in index["cat_cols"]), None)
    if cat_col is None and index["cat_cols"]:
        # Pick the first low-cardinality non-ID categorical column
        cat_col = next((c for c in index["cat_cols"] if 2 <= df[c].nunique(dropna=True) <= 25), index["cat_cols"][0])

    met_col = next((c for c in mentioned if c in index["numeric_cols"]), None)
    if met_col is None and index["numeric_cols"] and sql_fn != "COUNT":
        met_col = index["numeric_cols"][0]

    where_sql, where_desc = _build_where_sql(filters, num_cond)

    if cat_col and (met_col or sql_fn == "COUNT"):
        if sql_fn == "COUNT":
            alias = "row_count"
            agg_expr = "COUNT(*)"
        else:
            alias = f"{agg_label}_{met_col}"
            agg_expr = f"{sql_fn}(TRY_CAST({_quote_ident(met_col)} AS DOUBLE))"

        sql = (
            f"SELECT {_quote_ident(cat_col)}, {agg_expr} AS {_quote_ident(alias)}, COUNT(*) AS rows "
            f"FROM dataset{where_sql} "
            f"GROUP BY {_quote_ident(cat_col)} "
            f"ORDER BY 2 DESC LIMIT 50"
        )
        res = query(sql, table_name="dataset", parquet_path=parquet_path, df=df)
        fig = None
        if not res.empty and len(res) > 1:
            fig = px.bar(
                res.head(25),
                x=cat_col,
                y=alias,
                color=cat_col if len(res) <= 15 else None,
                title=f"{agg_label.title()} {met_col or 'Rows'} by {cat_col}",
                color_discrete_sequence=colors,
            )
            fig = _apply_theme(fig, height=390)

        summary_line = f"📊 Computed **{agg_label} {met_col or 'count'}** grouped by `{cat_col}`"
        if not res.empty:
            summary_line += f" — highest is **{res.iloc[0, 0]}** ({res.iloc[0, 1]:,.2f}), lowest is **{res.iloc[-1, 0]}** ({res.iloc[-1, 1]:,.2f})."
        return {
            "intent": "group_agg",
            "answer": summary_line,
            "sql": sql,
            "dataframe": res,
            "figure": fig,
            "follow_ups": [f"What drives {met_col}?" if met_col else "What stands out in this dataset?", "Find anomalies and outliers"],
        }

    # Final fallback: dataset summary
    return answer_question("summarize dataset", df, parquet_path=parquet_path, dataset_name=dataset_name)
