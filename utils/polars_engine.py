"""
polars_engine.py — Polars-accelerated computation paths for Breeze AI.
Drop-in replacements for the heaviest Pandas operations.
All functions accept a Pandas DataFrame and return plain Python objects.
Falls back gracefully if Polars is not installed.
"""

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    pl = None
    HAS_POLARS = False

import numpy as np


def _to_pl(pdf):
    """Convert Pandas DataFrame to Polars LazyFrame (numeric cols only)."""
    return pl.from_pandas(pdf.select_dtypes(include=[np.number])).lazy()


# ── Data Quality (replaces assess_data_quality hot loop) ──

def polars_quality_scores(pdf):
    """Compute completeness, uniqueness, consistency, validity in parallel."""
    if not HAS_POLARS:
        return None

    nrows, ncols = pdf.shape
    total_cells = nrows * ncols

    # Completeness
    null_count = pdf.isna().sum().sum()
    completeness = (1 - null_count / total_cells) * 100 if total_cells else 100

    # Uniqueness
    dup_pct = pdf.duplicated().mean() * 100
    uniqueness = 100 - dup_pct

    # Consistency — z-score outliers via Polars (the expensive part)
    plf = _to_pl(pdf)
    num_cols = plf.collect_schema().names()

    if num_cols:
        stats = plf.select([
            *[((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).abs().gt(3).mean().alias(f"out_{c}")
              for c in num_cols]
        ]).collect().row(0)

        consistency_scores = [100 - min(pct * 100 * 5, 100) for pct in stats]
        consistency = np.mean(consistency_scores)
    else:
        consistency = 100.0

    # Validity — check mis-typed string cols (cheap, keep in Python)
    validity = 100.0
    import pandas as pd
    for col in pdf.select_dtypes(include=['object', 'string']).columns:
        try:
            if pd.to_numeric(pdf[col], errors='coerce').notna().mean() > 0.8:
                validity -= 5
        except Exception:
            pass
    validity = max(validity, 0)

    overall = completeness * 0.4 + uniqueness * 0.2 + consistency * 0.2 + validity * 0.2

    return {k: round(v, 1) for k, v in {
        'completeness': completeness, 'uniqueness': uniqueness,
        'consistency': consistency, 'validity': validity, 'overall': overall,
    }.items()}


# ── Z-Score Anomaly Detection (replaces per-column scipy.stats.zscore) ──

def polars_zscore_outliers(pdf, threshold=3):
    """Return per-column outlier counts + combined mask using Polars vectorized z-scores."""
    if not HAS_POLARS:
        return None

    num_pdf = pdf.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
    if num_pdf.shape[1] == 0:
        return None

    plf = pl.from_pandas(num_pdf.fillna(num_pdf.median())).lazy()
    cols = plf.collect_schema().names()

    # Compute z-scores for all columns in one pass
    z_exprs = [((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).abs().alias(c) for c in cols]
    z_df = plf.select(z_exprs).collect()

    # Per-column outlier details
    details = []
    for c in cols:
        z_col = z_df[c]
        mask = z_col > threshold
        count = mask.sum()
        if count > 0:
            # Use numpy boolean mask directly — avoids Polars Schema mismatch
            mask_np = mask.to_numpy()
            outlier_values = num_pdf[c].values[mask_np]
            details.append({
                'column': c,
                'outlier_count': int(count),
                'outlier_pct': round(count / len(num_pdf) * 100, 2),
                'min_outlier': round(float(outlier_values.min()), 2),
                'max_outlier': round(float(outlier_values.max()), 2),
                'column_mean': round(float(num_pdf[c].mean()), 2),
                'column_std': round(float(num_pdf[c].std()), 2),
            })

    details.sort(key=lambda x: x['outlier_count'], reverse=True)

    # Combined row-level mask
    any_outlier = z_df.select([
        pl.any_horizontal(*[pl.col(c) > threshold for c in cols]).alias("flag")
    ])["flag"].to_pandas()

    return {'details': details, 'mask': any_outlier}


# ── Correlation Pair Extraction (replaces nested O(n²) loop) ──

def polars_correlations(pdf, threshold=0.4):
    """Compute correlation matrix and extract strong pairs using Polars."""
    if not HAS_POLARS:
        return None

    num_pdf = pdf.select_dtypes(include=[np.number])
    if num_pdf.shape[1] < 2:
        return None

    plf = pl.from_pandas(num_pdf)
    # Polars pearson_corr is pairwise — build matrix efficiently
    cols = plf.columns
    n = len(cols)

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            r = plf.select(pl.corr(cols[i], cols[j])).item()
            if r is not None and abs(r) >= threshold:
                pairs.append({
                    'col1': cols[i], 'col2': cols[j],
                    'correlation': round(r, 4),
                    'abs_correlation': round(abs(r), 4),
                    'direction': 'Positive' if r > 0 else 'Negative',
                    'strength': 'Very Strong' if abs(r) > 0.8 else 'Strong' if abs(r) > 0.6 else 'Moderate',
                })

    pairs.sort(key=lambda x: x['abs_correlation'], reverse=True)
    return pairs


# ── Summary Stats (replaces per-column Pandas loops) ──

def polars_numeric_stats(pdf, max_cols=8):
    """Compute mean/std/min/max/cv for numeric columns in one Polars pass."""
    if not HAS_POLARS:
        return None

    num_pdf = pdf.select_dtypes(include=[np.number])
    if num_pdf.shape[1] == 0:
        return []

    cols = num_pdf.columns[:max_cols].tolist()
    plf = pl.from_pandas(num_pdf[cols]).lazy()

    result = plf.select([
        *[pl.col(c).mean().alias(f"{c}__mean") for c in cols],
        *[pl.col(c).std().alias(f"{c}__std") for c in cols],
        *[pl.col(c).min().alias(f"{c}__min") for c in cols],
        *[pl.col(c).max().alias(f"{c}__max") for c in cols],
    ]).collect().row(0)

    stats = []
    n = len(cols)
    for i, c in enumerate(cols):
        mean, std, mn, mx = result[i], result[n+i], result[2*n+i], result[3*n+i]
        cv = (std / abs(mean) * 100) if (mean is not None and mean != 0 and std is not None) else 0
        stats.append({'col': c, 'mean': mean, 'std': std, 'min': mn, 'max': mx, 'cv': cv})

    return stats


# ── Insight Detection (replaces per-column skew/zero/nunique loops) ──

def polars_column_diagnostics(pdf, max_cols=10):
    """Compute skewness, zero-pct, nunique for numeric columns in bulk."""
    if not HAS_POLARS:
        return None

    num_pdf = pdf.select_dtypes(include=[np.number])
    if num_pdf.shape[1] == 0:
        return []

    cols = num_pdf.columns[:max_cols].tolist()
    plf = pl.from_pandas(num_pdf[cols]).lazy()

    result = plf.select([
        *[pl.col(c).skew().alias(f"{c}__skew") for c in cols],
        *[(pl.col(c) == 0).mean().alias(f"{c}__zero") for c in cols],
        *[pl.col(c).n_unique().alias(f"{c}__nuniq") for c in cols],
    ]).collect().row(0)

    diags = []
    n = len(cols)
    for i, c in enumerate(cols):
        diags.append({
            'col': c,
            'skew': result[i],
            'zero_pct': result[n + i] * 100 if result[n + i] else 0,
            'nunique': result[2 * n + i],
        })

    return diags
