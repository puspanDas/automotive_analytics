"""
breeze_engine.py — Breeze AI: Automated insights, anomaly detection, and data intelligence engine.
Upgrade 3: Polars-accelerated computation paths with Pandas fallback.
"""

import pandas as pd
import numpy as np
import streamlit as st
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from utils.duckdb_engine import compute_df_hash, get_compute_semaphore

try:
    from utils.polars_engine import (
        polars_quality_scores, polars_zscore_outliers, polars_correlations,
        polars_numeric_stats, polars_column_diagnostics, HAS_POLARS
    )
except ImportError:
    HAS_POLARS = False

try:
    from utils.native_accel import (
        native_batch_column_stats, native_zscore_outliers, HAS_NATIVE
    )
except ImportError:
    HAS_NATIVE = False
    native_batch_column_stats = lambda df: None
    native_zscore_outliers = lambda arr, **kw: None


@st.cache_data(ttl=600, show_spinner=False)
def _run_full_analysis_cached(dataset_hash: str, _df: pd.DataFrame, target_col=None, is_automotive_data=False):
    """Cached full Breeze AI analysis keyed on immutable dataset hash."""
    with get_compute_semaphore():
        corr_results = find_correlations(_df)
        anomaly_results = _detect_anomalies_impl(_df, is_automotive_data=is_automotive_data)

        corr_matrix = corr_results.get('matrix')
        z_outlier_pcts = anomaly_results.get('_z_outlier_pcts')

        return {
            'summary': generate_summary(_df),
            'correlations': corr_results,
            'anomalies': anomaly_results,
            'insights': generate_insights(_df),
            'chart_suggestions': suggest_charts(_df, _precomputed_corr=corr_matrix),
            'data_quality': assess_data_quality(_df, _precomputed_z_pcts=z_outlier_pcts),
            'verdict': _generate_executive_verdict_impl(_df, target_col) if target_col else None,
        }


def run_full_analysis(df, target_col=None, is_automotive_data=False):
    """
    Run the complete Breeze AI analysis suite on a DataFrame.
    Gated by Semaphore(2) and cached across sessions via @st.cache_data(ttl=600).
    """
    d_hash = compute_df_hash(df)
    return _run_full_analysis_cached(
        d_hash, df, target_col=target_col, is_automotive_data=is_automotive_data
    )


# ══════════════════════════════════════════════════════
# Statistical Summary
# ══════════════════════════════════════════════════════

def generate_summary(df):
    """Generate a plain-English statistical summary of the dataset."""
    summaries = []
    
    summaries.append(f"📋 **Dataset Overview**: {len(df):,} rows × {len(df.columns)} columns")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    
    summaries.append(f"📊 **Column Types**: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical, {len(datetime_cols)} datetime")
    
    # Missing data summary
    total_missing = df.isna().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (total_missing / total_cells) * 100 if total_cells > 0 else 0
    
    if total_missing > 0:
        summaries.append(f"⚠️ **Missing Data**: {total_missing:,} missing values ({missing_pct:.1f}% of all cells)")
        top_missing = df.isna().sum().sort_values(ascending=False)
        top_missing = top_missing[top_missing > 0].head(3)
        for col, count in top_missing.items():
            pct = (count / len(df)) * 100
            summaries.append(f"   → `{col}`: {count} missing ({pct:.1f}%)")
    else:
        summaries.append("✅ **Data Completeness**: No missing values detected!")
    
    # Duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        summaries.append(f"🔄 **Duplicates**: {dup_count} duplicate rows found ({dup_count/len(df)*100:.1f}%)")
    else:
        summaries.append("✅ **No duplicate** rows detected")
    
    # Key numeric stats — Polars > C++ Native > Pandas fallback
    if numeric_cols:
        summaries.append("\n📈 **Key Numeric Statistics**:")
        pl_stats = polars_numeric_stats(df) if HAS_POLARS else None
        if not pl_stats and HAS_NATIVE:
            pl_stats = native_batch_column_stats(df.select_dtypes(include=[np.number]))
        if pl_stats:
            for s in pl_stats:
                variance_note = " ⚡ *High variance*" if s['cv'] > 80 else ""
                summaries.append(f"   → `{s['col']}`: mean={s['mean']:.2f}, std={s['std']:.2f}, range=[{s['min']:.2f}, {s['max']:.2f}]{variance_note}")
        else:
            for col in numeric_cols[:8]:
                col_data = df[col]
                mean_val, std_val = col_data.mean(), col_data.std()
                cv = (std_val / abs(mean_val) * 100) if (mean_val != 0 and pd.notna(mean_val) and pd.notna(std_val)) else 0
                variance_note = " ⚡ *High variance*" if cv > 80 else ""
                summaries.append(f"   → `{col}`: mean={mean_val:.2f}, std={std_val:.2f}, range=[{col_data.min():.2f}, {col_data.max():.2f}]{variance_note}")
    
    # Key categorical stats
    if categorical_cols:
        summaries.append("\n🏷️ **Categorical Columns**:")
        for col in categorical_cols[:5]:
            vc = df[col].value_counts()
            n_unique = len(vc)
            # Use value_counts result directly instead of redundant .mode() call
            top_val = vc.index[0] if len(vc) > 0 else 'N/A'
            top_freq = vc.iloc[0] if len(vc) > 0 else 0
            summaries.append(f"   → `{col}`: {n_unique} unique values, most common: '{top_val}' ({top_freq} rows)")
    
    return summaries


# ══════════════════════════════════════════════════════
# Correlation Analysis
# ══════════════════════════════════════════════════════

def find_correlations(df, threshold=0.4):
    """Find significant correlations between numeric columns. Polars-accelerated."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return {'matrix': None, 'strong_pairs': [], 'narrative': ['Not enough numeric columns for correlation analysis.']}
    
    corr_matrix = numeric_df.corr()
    
    # Try Polars fast path for pair extraction
    pl_pairs = polars_correlations(df, threshold) if HAS_POLARS else None
    
    if pl_pairs is not None:
        # Polars gave us pairs without p-values — add them via scipy
        strong_pairs = []
        for p in pl_pairs:
            valid = numeric_df[[p['col1'], p['col2']]].dropna()
            _, p_val = stats.pearsonr(valid[p['col1']], valid[p['col2']]) if len(valid) > 2 else (0, 1.0)
            strong_pairs.append({**p, 'p_value': p_val, 'significant': p_val < 0.05})
    else:
        # Pandas fallback
        strong_pairs = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = corr_matrix.iloc[i, j]
                if abs(r) >= threshold:
                    valid = numeric_df[[cols[i], cols[j]]].dropna()
                    _, p_val = stats.pearsonr(valid[cols[i]], valid[cols[j]]) if len(valid) > 2 else (0, 1.0)
                    strong_pairs.append({
                        'col1': cols[i], 'col2': cols[j],
                        'correlation': round(r, 4), 'abs_correlation': round(abs(r), 4),
                        'direction': 'Positive' if r > 0 else 'Negative',
                        'strength': 'Very Strong' if abs(r) > 0.8 else 'Strong' if abs(r) > 0.6 else 'Moderate',
                        'p_value': p_val, 'significant': p_val < 0.05,
                    })
        strong_pairs.sort(key=lambda x: x['abs_correlation'], reverse=True)
    
    # Generate narrative
    narrative = []
    if strong_pairs:
        narrative.append(f"🔗 Found **{len(strong_pairs)} significant correlations** (|r| ≥ {threshold}):")
        for pair in strong_pairs[:5]:
            sig = "✅ Significant" if pair['significant'] else "❌ Not significant"
            narrative.append(
                f"   → `{pair['col1']}` ↔ `{pair['col2']}`: **r = {pair['correlation']:.3f}** "
                f"({pair['strength']} {pair['direction']}) | p={pair['p_value']:.4f} {sig}"
            )
    else:
        narrative.append("No strong correlations (|r| ≥ 0.4) found between numeric columns.")
    
    return {'matrix': corr_matrix, 'strong_pairs': strong_pairs, 'narrative': narrative}


# ══════════════════════════════════════════════════════
# Anomaly Detection
# ══════════════════════════════════════════════════════

SMART_SAMPLE_THRESHOLD = 50_000


def detect_anomalies(df, contamination=0.05, is_automotive_data=False):
    """Detect anomalies using Isolation Forest and Z-score methods (Semaphore(2)-gated)."""
    with get_compute_semaphore():
        return _detect_anomalies_impl(df, contamination=contamination, is_automotive_data=is_automotive_data)


def _detect_anomalies_impl(df, contamination=0.05, is_automotive_data=False):
    """Internal anomaly detection implementation (callers hold compute semaphore)."""
    numeric_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
    
    if numeric_df.shape[1] < 1 or numeric_df.shape[0] < 10:
        return {'anomaly_mask': None, 'count': 0, 'details': [], 'narrative': ['Insufficient data for anomaly detection.'], 'sampled': False}
    
    # Smart Downsampling for large datasets
    sampled = False
    original_len = len(numeric_df)
    if original_len > SMART_SAMPLE_THRESHOLD:
        numeric_df = numeric_df.sample(n=SMART_SAMPLE_THRESHOLD, random_state=42)
        sampled = True
    
    numeric_clean = numeric_df.fillna(numeric_df.median())
    
    # Z-Score anomalies — Polars > C++ Native > scipy fallback
    pl_result = polars_zscore_outliers(numeric_df) if HAS_POLARS else None
    z_outlier_pcts = {}  # shared with assess_data_quality to avoid recomputation
    
    if pl_result:
        details = pl_result['details']
        z_anomalies = pl_result['mask'].values
        # Extract outlier percentages from Polars results for sharing with assess_data_quality
        for d in details:
            z_outlier_pcts[d['column']] = d.get('outlier_pct', 0)
    elif HAS_NATIVE:
        # C++ native z-score path (~10× faster than scipy)
        details = []
        col_masks = []
        for col in numeric_clean.columns:
            result = native_zscore_outliers(numeric_clean[col].values, threshold=3.0)
            if result is None:
                # Native failed for this column, fall through to scipy below
                details = None
                break
            count, mask = result
            col_masks.append(mask)
            outlier_pct = (count / len(numeric_clean)) * 100
            z_outlier_pcts[col] = outlier_pct
            if count > 0:
                outlier_values = numeric_clean[col].values[mask]
                details.append({
                    'column': col, 'outlier_count': int(count),
                    'outlier_pct': round(count / len(df) * 100, 2),
                    'min_outlier': round(float(outlier_values.min()), 2),
                    'max_outlier': round(float(outlier_values.max()), 2),
                    'column_mean': round(float(numeric_clean[col].mean()), 2),
                    'column_std': round(float(numeric_clean[col].std()), 2),
                })
        if details is not None:
            details.sort(key=lambda x: x['outlier_count'], reverse=True)
            z_anomalies = np.any(col_masks, axis=0) if col_masks else np.zeros(len(numeric_clean), dtype=bool)
        else:
            # Native failed — fall through to scipy
            z_scores = np.abs(stats.zscore(numeric_clean, nan_policy='omit'))
            z_anomalies = (z_scores > 3).any(axis=1)
            details = []
            z_outlier_pcts = {}
            for i, col in enumerate(numeric_clean.columns):
                col_z = z_scores[:, i] if isinstance(z_scores, np.ndarray) else z_scores.iloc[:, i].values
                outlier_mask = col_z > 3
                outlier_count = outlier_mask.sum()
                outlier_pct = (outlier_count / len(numeric_clean)) * 100
                z_outlier_pcts[col] = outlier_pct
                if outlier_count > 0:
                    outlier_values = numeric_clean[col].values[outlier_mask]
                    details.append({
                        'column': col, 'outlier_count': int(outlier_count),
                        'outlier_pct': round(outlier_count / len(df) * 100, 2),
                        'min_outlier': round(float(outlier_values.min()), 2),
                        'max_outlier': round(float(outlier_values.max()), 2),
                        'column_mean': round(float(numeric_clean[col].mean()), 2),
                        'column_std': round(float(numeric_clean[col].std()), 2),
                    })
            details.sort(key=lambda x: x['outlier_count'], reverse=True)
    else:
        # Compute z-scores ONCE for all columns (was previously done 1+N times)
        z_scores = np.abs(stats.zscore(numeric_clean, nan_policy='omit'))
        z_anomalies = (z_scores > 3).any(axis=1)
        details = []
        for i, col in enumerate(numeric_clean.columns):
            col_z = z_scores[:, i] if isinstance(z_scores, np.ndarray) else z_scores.iloc[:, i].values
            outlier_mask = col_z > 3
            outlier_count = outlier_mask.sum()
            outlier_pct = (outlier_count / len(numeric_clean)) * 100
            z_outlier_pcts[col] = outlier_pct
            if outlier_count > 0:
                outlier_values = numeric_clean[col].values[outlier_mask]
                details.append({
                    'column': col, 'outlier_count': int(outlier_count),
                    'outlier_pct': round(outlier_count / len(df) * 100, 2),
                    'min_outlier': round(float(outlier_values.min()), 2),
                    'max_outlier': round(float(outlier_values.max()), 2),
                    'column_mean': round(float(numeric_clean[col].mean()), 2),
                    'column_std': round(float(numeric_clean[col].std()), 2),
                })
        details.sort(key=lambda x: x['outlier_count'], reverse=True)
    
    # Isolation Forest (sklearn — unchanged)
    try:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(numeric_clean)
        iso_forest = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
        iso_labels = iso_forest.fit_predict(scaled)
        iso_anomalies = iso_labels == -1
    except Exception:
        iso_anomalies = z_anomalies
    
    combined_mask = z_anomalies | iso_anomalies
    anomaly_count = combined_mask.sum()
    
    # Narrative
    narrative = []
    engine_tag = " ⚡Polars" if (HAS_POLARS and pl_result) else ""
    if is_automotive_data:
        narrative.append(f"🔬 **Anomaly Detection{engine_tag}** (Mechanical/Fleet Outliers):")
    else:
        narrative.append(f"🔬 **Anomaly Detection{engine_tag}** (Statistical Anomalies):")
    if sampled:
        narrative.append(f"💡 *Dataset exceeds {SMART_SAMPLE_THRESHOLD:,} rows. ML models trained on a representative sample.*")
    narrative.append(f"   → **{anomaly_count}** anomalous rows detected ({anomaly_count/len(numeric_clean)*100:.1f}% of analyzed data)")
    
    if details:
        narrative.append(f"\n📌 **Columns with Z-Score Outliers (|z| > 3)**:")
        for d in details[:5]:
            narrative.append(
                f"   → `{d['column']}`: {d['outlier_count']} outliers "
                f"(range: {d['min_outlier']} to {d['max_outlier']}, "
                f"mean: {d['column_mean']}, std: {d['column_std']})"
            )
    
    return {
        'anomaly_mask': combined_mask, 'count': int(anomaly_count),
        'details': details, 'narrative': narrative, 'sampled': sampled,
        '_z_outlier_pcts': z_outlier_pcts or None,
    }


# ══════════════════════════════════════════════════════
# Automated Insights Generator
# ══════════════════════════════════════════════════════

def generate_insights(df):
    """Generate automated key insights from the dataset. Polars-accelerated diagnostics."""
    insights = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    
    # 1. Skewness + zero-pct + nunique — Polars bulk computation
    pl_diags = polars_column_diagnostics(df) if HAS_POLARS else None
    
    if pl_diags:
        for d in pl_diags:
            # Skewness
            if d['skew'] is not None and abs(d['skew']) > 1.5:
                direction = "right-skewed (positively)" if d['skew'] > 0 else "left-skewed (negatively)"
                insights.append({
                    'type': 'distribution', 'severity': 'info', 'icon': '📐',
                    'title': f"`{d['col']}` is highly {direction}",
                    'detail': f"Skewness = {d['skew']:.2f}. Consider using median or log-transformation.",
                })
            # Zero-dominated
            if d['zero_pct'] > 50:
                insights.append({
                    'type': 'distribution', 'severity': 'info', 'icon': '0️⃣',
                    'title': f"`{d['col']}` is dominated by zeros",
                    'detail': f"{d['zero_pct']:.1f}% of values are zero.",
                })
            # Potential categorical
            if 1 < d['nunique'] <= 5:
                insights.append({
                    'type': 'quality', 'severity': 'info', 'icon': '🏷️',
                    'title': f"`{d['col']}` may be categorical",
                    'detail': f"Only {d['nunique']} unique values. Consider treating as a category.",
                })
    else:
        # Pandas fallback
        for col in numeric_cols[:10]:
            skew = df[col].skew()
            if abs(skew) > 1.5:
                direction = "right-skewed (positively)" if skew > 0 else "left-skewed (negatively)"
                insights.append({
                    'type': 'distribution', 'severity': 'info', 'icon': '📐',
                    'title': f'`{col}` is highly {direction}',
                    'detail': f'Skewness = {skew:.2f}. Consider using median or log-transformation.',
                })
        for col in numeric_cols:
            if df[col].nunique() <= 5 and df[col].nunique() > 1:
                insights.append({
                    'type': 'quality', 'severity': 'info', 'icon': '🏷️',
                    'title': f'`{col}` may be categorical',
                    'detail': f'Only {df[col].nunique()} unique values.',
                })
        for col in numeric_cols:
            zero_pct = (df[col] == 0).fillna(False).mean() * 100
            if zero_pct > 50:
                insights.append({
                    'type': 'distribution', 'severity': 'info', 'icon': '0️⃣',
                    'title': f'`{col}` is dominated by zeros',
                    'detail': f'{zero_pct:.1f}% of values are zero.',
                })
    
    # 2. High cardinality warnings (cheap — stays in Pandas)
    for col in categorical_cols:
        ratio = df[col].nunique() / len(df)
        if ratio > 0.9 and len(df) > 50:
            insights.append({
                'type': 'quality', 'severity': 'warning', 'icon': '🆔',
                'title': f'`{col}` appears to be an ID column',
                'detail': f'{df[col].nunique()} unique values out of {len(df)} rows ({ratio*100:.0f}%).',
            })
    
    # 3. Constant columns
    for col in df.columns:
        if df[col].nunique() <= 1:
            insights.append({
                'type': 'quality', 'severity': 'warning', 'icon': '🔒',
                'title': f'`{col}` is constant',
                'detail': 'Only one unique value — no analytical value.',
            })
    
    # 4. Bimodal detection
    for col in numeric_cols[:8]:
        data = df[col].dropna()
        if len(data) > 50:
            q1, q3 = data.quantile(0.25), data.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0 and abs(data.mean() - data.median()) > 0.5 * iqr:
                insights.append({
                    'type': 'distribution', 'severity': 'info', 'icon': '🔀',
                    'title': f'`{col}` may have a bimodal distribution',
                    'detail': f'Mean ({data.mean():.2f}) differs significantly from median ({data.median():.2f}).',
                })
    
    severity_order = {'warning': 0, 'info': 1}
    insights.sort(key=lambda x: severity_order.get(x['severity'], 2))
    return insights


# ══════════════════════════════════════════════════════
# Chart Suggestions
# ══════════════════════════════════════════════════════

def suggest_charts(df, _precomputed_corr=None):
    """Auto-suggest the best visualizations for the dataset.
    Accepts optional pre-computed correlation matrix to avoid recomputation."""
    suggestions = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    
    # Suggest correlation heatmap if many numeric cols
    if len(numeric_cols) >= 3:
        suggestions.append({
            'chart': 'Heatmap',
            'title': 'Correlation Heatmap (All Numeric Columns)',
            'why': f'With {len(numeric_cols)} numeric columns, a heatmap quickly reveals hidden relationships and multicollinearity.',
            'config': {'type': 'heatmap'},
        })
    
    # Suggest scatter for top correlated pairs
    if len(numeric_cols) >= 2:
        corr = _precomputed_corr if _precomputed_corr is not None else df[numeric_cols].corr()
        for i in range(len(numeric_cols)):
            for j in range(i+1, len(numeric_cols)):
                r = abs(corr.iloc[i, j])
                if r > 0.5:
                    suggestions.append({
                        'chart': 'Scatter',
                        'title': f'Scatter: {numeric_cols[i]} vs {numeric_cols[j]}',
                        'why': f'Correlation of {corr.iloc[i,j]:.2f} detected. A scatter plot will reveal the nature of this relationship (linear, clusters, outliers).',
                        'config': {'type': 'scatter', 'x': numeric_cols[i], 'y': numeric_cols[j]},
                    })
                if len(suggestions) > 8:
                    break
    
    # Suggest box plots for categorical vs numeric
    for cat_col in categorical_cols[:3]:
        if 2 <= df[cat_col].nunique() <= 15:
            for num_col in numeric_cols[:3]:
                suggestions.append({
                    'chart': 'Box Plot',
                    'title': f'Box: {num_col} by {cat_col}',
                    'why': f'Compare distribution of {num_col} across {df[cat_col].nunique()} categories of {cat_col}.',
                    'config': {'type': 'box', 'x': cat_col, 'y': num_col},
                })
    
    # Suggest distribution for key numeric cols
    for col in numeric_cols[:3]:
        suggestions.append({
            'chart': 'Histogram',
            'title': f'Distribution of {col}',
            'why': f'Understand the spread, central tendency, and potential outliers in {col}.',
            'config': {'type': 'histogram', 'x': col},
        })
    
    return suggestions[:12]


# ══════════════════════════════════════════════════════
# Data Quality Assessment
# ══════════════════════════════════════════════════════

def assess_data_quality(df, _precomputed_z_pcts=None):
    """Compute a comprehensive data quality score. Polars-accelerated.
    Accepts optional pre-computed z-outlier percentages from detect_anomalies."""
    # Try Polars fast path (computes all scores in parallel)
    pl_scores = polars_quality_scores(df) if HAS_POLARS else None
    if pl_scores:
        return pl_scores
    
    # Pandas fallback
    scores = {}
    completeness = (1 - df.isna().mean().mean()) * 100
    scores['completeness'] = round(completeness, 1)
    
    dup_pct = df.duplicated().mean() * 100
    scores['uniqueness'] = round(100 - dup_pct, 1)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    consistency_scores = []
    if _precomputed_z_pcts:
        # Reuse z-outlier percentages from detect_anomalies (avoids recomputing z-scores)
        for col in numeric_cols:
            outlier_pct = _precomputed_z_pcts.get(col, 0)
            consistency_scores.append(100 - min(outlier_pct * 5, 100))
    else:
        for col in numeric_cols:
            data = df[col].dropna()
            if len(data) > 0:
                z = np.abs(stats.zscore(data))
                outlier_pct = (z > 3).mean() * 100
            else:
                outlier_pct = 0
            consistency_scores.append(100 - min(outlier_pct * 5, 100))
    scores['consistency'] = round(np.mean(consistency_scores) if consistency_scores else 100, 1)
    
    validity_score = 100
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                if pd.to_numeric(df[col], errors='coerce').notna().mean() > 0.8:
                    validity_score -= 5
            except Exception:
                pass
    scores['validity'] = round(max(validity_score, 0), 1)
    
    scores['overall'] = round(
        scores['completeness'] * 0.4 + scores['uniqueness'] * 0.2 +
        scores['consistency'] * 0.2 + scores['validity'] * 0.2, 1)
    return scores


# ══════════════════════════════════════════════════════
# One-Click Data Cleaning
# ══════════════════════════════════════════════════════

def detect_cleaning_issues(df):
    """Detect all data quality issues that can be auto-cleaned."""
    issues = []
    
    # 1. Missing values
    missing_cols = df.columns[df.isna().any()].tolist()
    total_missing = df.isna().sum().sum()
    if total_missing > 0:
        issues.append({
            'type': 'missing_values',
            'icon': '🕳️',
            'title': 'Missing Values',
            'description': f'{total_missing:,} missing values across {len(missing_cols)} columns',
            'columns': missing_cols,
            'count': total_missing,
            'action': 'Fill numeric with median, categorical with mode',
        })
    
    # 2. Duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        issues.append({
            'type': 'duplicates',
            'icon': '🔄',
            'title': 'Duplicate Rows',
            'description': f'{dup_count} duplicate rows detected',
            'count': dup_count,
            'action': 'Remove all duplicate rows, keeping first occurrence',
        })
    
    # 3. Whitespace in string columns
    str_cols = df.select_dtypes(include=['object', 'string']).columns
    whitespace_cols = []
    whitespace_count = 0
    for col in str_cols:
        ws = df[col].dropna().apply(lambda x: x != x.strip() if isinstance(x, str) else False)
        if ws.any():
            whitespace_cols.append(col)
            whitespace_count += ws.sum()
    if whitespace_cols:
        issues.append({
            'type': 'whitespace',
            'icon': '✂️',
            'title': 'Leading/Trailing Whitespace',
            'description': f'{whitespace_count} values with extra whitespace in {len(whitespace_cols)} columns',
            'columns': whitespace_cols,
            'count': whitespace_count,
            'action': 'Strip whitespace from all string values',
        })
    
    # 4. Mixed case inconsistency
    mixed_case_cols = []
    for col in str_cols:
        values = df[col].dropna().unique()
        lower_unique = set(v.lower() for v in values if isinstance(v, str))
        if len(lower_unique) < len(values) * 0.9:
            mixed_case_cols.append(col)
    if mixed_case_cols:
        issues.append({
            'type': 'mixed_case',
            'icon': '🔤',
            'title': 'Inconsistent Casing',
            'description': f'{len(mixed_case_cols)} columns have mixed case values (e.g., "Sedan" vs "sedan")',
            'columns': mixed_case_cols,
            'count': len(mixed_case_cols),
            'action': 'Standardize to title case',
        })
    
    # 5. Potential numeric columns stored as strings
    numeric_as_str = []
    for col in str_cols:
        try:
            converted = pd.to_numeric(df[col], errors='coerce')
            valid_pct = converted.notna().mean()
            if valid_pct > 0.8:
                numeric_as_str.append(col)
        except Exception:
            pass
    if numeric_as_str:
        issues.append({
            'type': 'wrong_dtype',
            'icon': '🔢',
            'title': 'Numeric Values as Text',
            'description': f'{len(numeric_as_str)} columns contain numeric data stored as text',
            'columns': numeric_as_str,
            'count': len(numeric_as_str),
            'action': 'Convert to numeric data type',
        })
    
    # 6. Outliers (Z-score > 3) — Accelerated: Polars > C++ Native > vectorized NumPy
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_cols = []
    outlier_total = 0

    # Fast path 1: Polars bulk vectorized z-scores (single pass, all columns)
    pl_result = polars_zscore_outliers(df, threshold=3) if HAS_POLARS else None
    if pl_result and pl_result.get('details'):
        for d in pl_result['details']:
            outlier_cols.append(d['column'])
            outlier_total += d['outlier_count']

    # Fast path 2: C++ native batch z-score (per-column but in compiled C++)
    elif HAS_NATIVE:
        numeric_clean = df[numeric_cols].fillna(df[numeric_cols].median())
        for col in numeric_cols:
            if len(numeric_clean[col]) > 10:
                result = native_zscore_outliers(numeric_clean[col].values, threshold=3.0)
                if result is not None:
                    count, _ = result
                    if count > 0:
                        outlier_cols.append(col)
                        outlier_total += int(count)
                else:
                    # Native failed for this column — fallback to numpy for it
                    data = df[col].dropna()
                    if len(data) > 10:
                        mean, std = data.mean(), data.std()
                        if std > 0:
                            n_outliers = int((np.abs((data - mean) / std) > 3).sum())
                            if n_outliers > 0:
                                outlier_cols.append(col)
                                outlier_total += n_outliers

    # Fast path 3: Vectorized NumPy (single-pass matrix z-score instead of per-column scipy)
    else:
        numeric_df = df[numeric_cols].dropna(axis=1, how='all')
        if len(numeric_df) > 10 and numeric_df.shape[1] > 0:
            filled = numeric_df.fillna(numeric_df.median())
            means = filled.mean()
            stds = filled.std()
            valid_mask = stds > 0
            if valid_mask.any():
                z_matrix = np.abs((filled.loc[:, valid_mask] - means[valid_mask]) / stds[valid_mask])
                for col in z_matrix.columns:
                    n_outliers = int((z_matrix[col] > 3).sum())
                    if n_outliers > 0:
                        outlier_cols.append(col)
                        outlier_total += n_outliers

    if outlier_cols:
        issues.append({
            'type': 'outliers',
            'icon': '📊',
            'title': 'Statistical Outliers',
            'description': f'{outlier_total} extreme outliers (|z| > 3) across {len(outlier_cols)} columns',
            'columns': outlier_cols,
            'count': outlier_total,
            'action': 'Cap outliers at 1st/99th percentile (winsorize)',
        })
    
    return issues


def apply_cleaning(df, selected_fixes):
    """
    Apply selected cleaning operations to the DataFrame.
    Returns cleaned DataFrame and a log of changes made.
    """
    cleaned = df.copy()
    log = []
    
    for fix in selected_fixes:
        fix_type = fix['type']
        
        if fix_type == 'missing_values':
            before_missing = cleaned.isna().sum().sum()
            for col in cleaned.columns:
                if cleaned[col].isna().any():
                    if pd.api.types.is_numeric_dtype(cleaned[col]):
                        cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                    else:
                        mode_val = cleaned[col].mode()
                        if len(mode_val) > 0:
                            cleaned[col] = cleaned[col].fillna(mode_val.iloc[0])
            after_missing = cleaned.isna().sum().sum()
            log.append(f"✅ Filled **{before_missing - after_missing:,}** missing values (numeric→median, categorical→mode)")
        
        elif fix_type == 'duplicates':
            before_rows = len(cleaned)
            cleaned = cleaned.drop_duplicates()
            removed = before_rows - len(cleaned)
            log.append(f"✅ Removed **{removed:,}** duplicate rows")
        
        elif fix_type == 'whitespace':
            count = 0
            for col in cleaned.select_dtypes(include=['object', 'string']).columns:
                str_mask = cleaned[col].notna()
                stripped = cleaned[col].str.strip()
                changed = str_mask & (cleaned[col] != stripped)
                count += changed.sum()
                cleaned[col] = stripped
            log.append(f"✅ Stripped whitespace from **{count:,}** values")
        
        elif fix_type == 'mixed_case':
            cols = fix.get('columns', [])
            for col in cols:
                if col in cleaned.columns:
                    cleaned[col] = cleaned[col].str.title()
            log.append(f"✅ Standardized casing in **{len(cols)}** columns")
        
        elif fix_type == 'wrong_dtype':
            cols = fix.get('columns', [])
            converted = 0
            for col in cols:
                if col in cleaned.columns:
                    cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')
                    converted += 1
            log.append(f"✅ Converted **{converted}** columns to numeric")
        
        elif fix_type == 'outliers':
            cols = fix.get('columns', [])
            capped = 0
            for col in cols:
                if col in cleaned.columns and pd.api.types.is_numeric_dtype(cleaned[col]):
                    q01 = cleaned[col].quantile(0.01)
                    q99 = cleaned[col].quantile(0.99)
                    before = ((cleaned[col] < q01) | (cleaned[col] > q99)).sum()
                    cleaned[col] = cleaned[col].clip(q01, q99)
                    capped += before
            log.append(f"✅ Capped **{capped:,}** outlier values (winsorized to 1st/99th percentile)")
    
    return cleaned, log


# ══════════════════════════════════════════════════════
# Executive Predictive Verdict
# ══════════════════════════════════════════════════════

def generate_executive_verdict(df, target_col):
    """Run a Random Forest model to extract feature importances (Semaphore(2)-gated)."""
    with get_compute_semaphore():
        return _generate_executive_verdict_impl(df, target_col)


def _generate_executive_verdict_impl(df, target_col):
    """
    Internal Random Forest predictive verdict implementation (callers hold compute semaphore).
    """
    try:
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder
        
        # Prepare data
        model_df = df.copy().dropna(subset=[target_col])
        if len(model_df) < 20:
            return {'status': 'error', 'message': 'Not enough data rows to run predictive analysis (need at least 20).'}
        
        # Smart Downsampling for large datasets
        sampled = False
        if len(model_df) > SMART_SAMPLE_THRESHOLD:
            model_df = model_df.sample(n=SMART_SAMPLE_THRESHOLD, random_state=42)
            sampled = True
            
        y = model_df[target_col]
        X = model_df.drop(columns=[target_col])
        
        # Determine task type
        is_classification = False
        is_non_numeric = not pd.api.types.is_numeric_dtype(y)
        if is_non_numeric or y.nunique() <= 10:
            is_classification = True
            
        # Encode target if classification
        if is_classification and is_non_numeric:
            le = LabelEncoder()
            y = le.fit_transform(y)
            
        # Handle features (encode categoricals, fill NaNs)
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns
        
        for col in numeric_cols:
            X.loc[:, col] = X[col].fillna(X[col].median())
            
        # Limit categorical columns to those with reasonable cardinality
        valid_cats = [col for col in categorical_cols if X[col].nunique() <= 20]
        
        if valid_cats:
            X_cat = pd.get_dummies(X[valid_cats], drop_first=True)
            X = pd.concat([X[numeric_cols], X_cat], axis=1)
        else:
            X = X[numeric_cols]
            
        if X.shape[1] == 0:
            return {'status': 'error', 'message': 'No valid features found to predict this target.'}
            
        # Train model
        if is_classification:
            model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
        else:
            model = RandomForestRegressor(n_estimators=50, random_state=42, max_depth=5)
            
        model.fit(X, y)
        
        # Get feature importances
        importances = model.feature_importances_
        feature_names = X.columns
        
        # Aggregate one-hot encoded importances back to original features
        agg_importances = {}
        for fname, imp in zip(feature_names, importances):
            # Match one-hot encoded features back to their original categorical column
            orig_name = fname
            for cat_col in valid_cats:
                if fname.startswith(cat_col + '_'):
                    orig_name = cat_col
                    break
            agg_importances[orig_name] = agg_importances.get(orig_name, 0) + imp
            
        # Sort and get top 3
        sorted_features = sorted(agg_importances.items(), key=lambda x: x[1], reverse=True)
        top_drivers = sorted_features[:3]
        
        # Generate narrative
        target_type_str = "Categorical (Classification)" if is_classification else "Continuous (Regression)"
        narrative = [
            f"🎯 **Target Variable**: `{target_col}` ({target_type_str})",
            f"🧠 **Model Used**: Random Forest {'Classifier' if is_classification else 'Regressor'} (trained on {len(X)} rows)"
        ]
        if sampled:
            narrative.append(f"💡 *Dataset exceeded {SMART_SAMPLE_THRESHOLD:,} rows. Model trained on a representative sample for optimal speed.*")
        
        if top_drivers and top_drivers[0][1] > 0.05:
            narrative.append(f"\\n🏆 **Top Predictive Drivers** (What influences `{target_col}` the most):")
            for i, (feat, imp) in enumerate(top_drivers):
                pct = imp * 100
                if pct > 1:
                    narrative.append(f"{i+1}. **{feat}** ({pct:.1f}% importance)")
                    
            narrative.append(f"\\n💡 **Executive Verdict**: According to our predictive engine, **{top_drivers[0][0]}** is the absolute strongest predictor of `{target_col}`. Changes in {top_drivers[0][0]} are highly likely to cause corresponding changes in the target. ")
            if len(top_drivers) > 1:
                narrative[-1] += f"Secondary influences include {top_drivers[1][0]}."
        else:
            narrative.append("\\n⚠️ **Verdict**: The model could not find any strong patterns. The target variable appears to be random or driven by external factors not present in the dataset.")
            
        return {
            'status': 'success',
            'narrative': narrative,
            'importances': [{'feature': f, 'importance': i} for f, i in sorted_features[:10]]
        }
        
    except Exception as e:
        return {'status': 'error', 'message': f'Failed to generate predictive verdict: {str(e)}'}
