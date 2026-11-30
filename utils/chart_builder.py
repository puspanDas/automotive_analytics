"""
chart_builder.py — Plotly chart factory with theme-aware automotive styling.
"""

import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd


def _get_theme_colors():
    """Get the active theme's color palette for Plotly charts."""
    try:
        from utils.theme_manager import get_current_theme
        t = get_current_theme()
        return {
            'primary': t['accent_primary'],
            'secondary': t['accent_secondary'],
            'success': t['accent_success'],
            'danger': t['accent_danger'],
            'purple': t['accent_purple'],
            'text': t['text_primary'],
            'text_secondary': t['text_secondary'],
            'bg_primary': t['bg_primary'],
            'bg_secondary': t['bg_secondary'],
            'primary_glow': t['accent_primary_glow'],
        }
    except Exception:
        # Fallback if theme_manager not available
        return {
            'primary': '#F59E0B',
            'secondary': '#3B82F6',
            'success': '#10B981',
            'danger': '#EF4444',
            'purple': '#8B5CF6',
            'text': '#E2E8F0',
            'text_secondary': '#94A3B8',
            'bg_primary': '#0B0D14',
            'bg_secondary': '#121520',
            'primary_glow': 'rgba(245, 158, 11, 0.35)',
        }


def _build_chart_colors():
    """Build the chart color sequence from the active theme."""
    tc = _get_theme_colors()
    return [
        tc['primary'], tc['secondary'], tc['success'], tc['danger'], tc['purple'],
        '#EC4899', '#06B6D4', '#F97316', '#6366F1', '#14B8A6'
    ]


# Keep a module-level alias for backward compatibility (used by automotive.py imports)
CHART_COLORS = ['#F59E0B', '#3B82F6', '#10B981', '#EF4444', '#8B5CF6',
                '#EC4899', '#06B6D4', '#F97316', '#6366F1', '#14B8A6']


def _build_dark_template():
    """Build a Plotly template that matches the active theme."""
    tc = _get_theme_colors()
    return go.layout.Template(
        layout=go.Layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=tc['text'], family='Inter, sans-serif'),
            title=dict(font=dict(size=16, color=tc['text'])),
            xaxis=dict(
                gridcolor='rgba(255,255,255,0.06)',
                zerolinecolor='rgba(255,255,255,0.1)',
                linecolor='rgba(255,255,255,0.1)',
            ),
            yaxis=dict(
                gridcolor='rgba(255,255,255,0.06)',
                zerolinecolor='rgba(255,255,255,0.1)',
                linecolor='rgba(255,255,255,0.1)',
            ),
            colorway=_build_chart_colors(),
            legend=dict(
                bgcolor='rgba(0,0,0,0)',
                font=dict(color=tc['text_secondary'], size=11),
            ),
            hoverlabel=dict(
                bgcolor=tc['bg_secondary'],
                font=dict(color=tc['text'], size=12),
                bordercolor=tc['primary']
            ),
        )
    )


# Module-level template alias for backward compatibility (used by master_test_script.py)
DARK_TEMPLATE = _build_dark_template()


def _apply_theme(fig, height=450):
    """Apply the active theme to a Plotly figure."""
    fig.update_layout(
        template=_build_dark_template(),
        height=height,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def create_chart(df, chart_type, x_col, y_col=None, agg='Mean', color_col=None, title=None, height=450, parquet_path=None, dataset_hash=None):
    """
    Universal chart factory.
    Supported types: Bar, Line, Scatter, Area, Pie, Donut, Histogram, Box, Heatmap, Violin.
    Uses DuckDB + Parquet GROUP BY when ``parquet_path`` is provided.
    """
    chart_type = chart_type.lower()
    colors = _build_chart_colors()
    
    if title is None:
        title = f"{chart_type.title()} Chart: {y_col or x_col}"
    
    # Aggregate data if needed (prefer multi-threaded DuckDB over Parquet)
    if y_col and agg and chart_type not in ('scatter', 'histogram', 'box', 'violin', 'heatmap'):
        if parquet_path:
            from utils.duckdb_engine import aggregate_for_chart_duckdb, compute_df_hash
            d_hash = dataset_hash or compute_df_hash(df)
            plot_df = aggregate_for_chart_duckdb(
                parquet_path, d_hash, x_col, y_col, agg=agg, color_col=color_col, _df_fallback=df
            )
        else:
            agg_map = {
                'Mean': 'mean', 'Sum': 'sum', 'Count': 'count',
                'Min': 'min', 'Max': 'max', 'Median': 'median'
            }
            agg_func = agg_map.get(agg, 'mean')
            
            group_cols = [x_col]
            if color_col and color_col != x_col:
                group_cols.append(color_col)
            
            try:
                plot_df = df.groupby(group_cols, observed=True)[y_col].agg(agg_func).reset_index()
            except Exception:
                plot_df = df
    else:
        plot_df = df
    
    try:
        if chart_type == 'bar':
            fig = px.bar(plot_df, x=x_col, y=y_col, color=color_col,
                         title=title, barmode='group',
                         color_discrete_sequence=colors)
        
        elif chart_type == 'line':
            fig = px.line(plot_df, x=x_col, y=y_col, color=color_col,
                          title=title, markers=True,
                          color_discrete_sequence=colors)
        
        elif chart_type == 'scatter':
            fig = px.scatter(plot_df, x=x_col, y=y_col, color=color_col,
                             title=title, opacity=0.7,
                             color_discrete_sequence=colors)
        
        elif chart_type == 'area':
            fig = px.area(plot_df, x=x_col, y=y_col, color=color_col,
                          title=title, color_discrete_sequence=colors)
        
        elif chart_type in ('pie', 'donut'):
            hole = 0.45 if chart_type == 'donut' else 0
            MAX_SLICES = 20  # prevent browser freeze on high-cardinality columns

            if y_col:
                # Aggregate then cap the number of slices
                pie_df = plot_df[[x_col, y_col]].copy()
                n_unique = pie_df[x_col].nunique()
                if n_unique > MAX_SLICES:
                    # Keep top 20 by value, bucket the rest
                    top_cats = (pie_df.groupby(x_col, observed=True)[y_col]
                                .sum().nlargest(MAX_SLICES).index)
                    pie_df.loc[~pie_df[x_col].isin(top_cats), x_col] = 'Other'
                    pie_df = pie_df.groupby(x_col, observed=True)[y_col].sum().reset_index()
                fig = px.pie(pie_df, names=x_col, values=y_col,
                             title=title, color_discrete_sequence=colors,
                             hole=hole)
            else:
                # No Y-axis: count occurrences of each X value
                vc = df[x_col].value_counts().reset_index()
                vc.columns = [x_col, 'Count']
                if len(vc) > MAX_SLICES:
                    top = vc.head(MAX_SLICES)
                    other_count = vc.iloc[MAX_SLICES:]['Count'].sum()
                    other_row = pd.DataFrame({x_col: ['Other'], 'Count': [other_count]})
                    vc = pd.concat([top, other_row], ignore_index=True)
                fig = px.pie(vc, names=x_col, values='Count',
                             title=title, color_discrete_sequence=colors,
                             hole=hole)
        
        elif chart_type == 'histogram':
            fig = px.histogram(plot_df, x=x_col, color=color_col, nbins=30,
                               title=title, color_discrete_sequence=colors,
                               opacity=0.85)
        
        elif chart_type == 'box':
            fig = px.box(plot_df, x=x_col if color_col or (plot_df[x_col].dtype == 'object') else None,
                         y=y_col or x_col, color=color_col,
                         title=title, color_discrete_sequence=colors)
        
        elif chart_type == 'violin':
            fig = px.violin(plot_df, x=x_col if color_col or (plot_df[x_col].dtype == 'object') else None,
                            y=y_col or x_col, color=color_col,
                            title=title, color_discrete_sequence=colors,
                            box=True)
        
        elif chart_type == 'heatmap':
            if y_col:
                pivot = plot_df.pivot_table(index=x_col, columns=color_col or y_col, 
                                             values=y_col, aggfunc='mean')
                fig = px.imshow(pivot, title=title, color_continuous_scale='YlOrRd',
                                aspect='auto')
            else:
                numeric_cols = plot_df.select_dtypes(include=[np.number]).columns.tolist()
                corr = plot_df[numeric_cols].corr()
                fig = px.imshow(corr, title=title, color_continuous_scale='RdBu_r',
                                aspect='auto', zmin=-1, zmax=1)
        
        else:
            fig = px.bar(plot_df, x=x_col, y=y_col, title=title,
                         color_discrete_sequence=colors)
        
        return _apply_theme(fig, height)
    
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Chart error: {str(e)}", showarrow=False,
                           font=dict(size=14, color='#EF4444'))
        return _apply_theme(fig, height)


def build_omni_chart(df, chart_type, x_col, y_col=None, color_col=None, size_col=None, facet_col=None, agg='Mean', title=None, height=550):
    """
    Advanced Omni-Chart Builder for Breeze AI v2.
    Supports almost all Plotly Express charts dynamically.
    """
    chart_type = chart_type.lower()
    colors = _build_chart_colors()
    
    if title is None:
        title = f"{chart_type.title()}: {y_col or x_col}"
        if facet_col:
            title += f" (by {facet_col})"
            
    # Prepare aggregation if needed
    if y_col and agg and chart_type not in ('scatter', 'scatter 3d', 'histogram', 'box', 'violin', 'density heatmap'):
        agg_map = {
            'Mean': 'mean', 'Sum': 'sum', 'Count': 'count',
            'Min': 'min', 'Max': 'max', 'Median': 'median'
        }
        agg_func = agg_map.get(agg, 'mean')
        
        group_cols = [x_col]
        for col in [color_col, facet_col]:
            if col and col not in group_cols:
                group_cols.append(col)
                
        try:
            plot_df = df.groupby(group_cols, observed=True)[y_col].agg(agg_func).reset_index()
        except Exception:
            plot_df = df
    else:
        plot_df = df

    # Drop NaNs for size_col if using scatter to avoid plotly errors
    if size_col and chart_type in ('scatter', 'scatter 3d'):
        plot_df = plot_df.dropna(subset=[size_col]).copy()
        # Ensure positive sizes
        if pd.api.types.is_numeric_dtype(plot_df[size_col]):
            min_val = plot_df[size_col].min()
            if min_val <= 0:
                plot_df[size_col] = plot_df[size_col] - min_val + 1

    try:
        kwargs = {
            'data_frame': plot_df, 'x': x_col, 'y': y_col, 
            'color': color_col, 'facet_col': facet_col, 
            'title': title, 'color_discrete_sequence': colors
        }
        
        # Remove Nones from kwargs
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        if chart_type == 'bar':
            fig = px.bar(**kwargs, barmode='group')
        elif chart_type == 'line':
            fig = px.line(**kwargs, markers=True)
        elif chart_type == 'scatter':
            if size_col: kwargs['size'] = size_col
            fig = px.scatter(**kwargs, opacity=0.7)
        elif chart_type == 'scatter 3d':
            if size_col: kwargs['size'] = size_col
            # For 3D we need a Z axis. Let's use size_col as Z if y is used.
            # Actually, standard 3D needs x, y, z. We'll use facet_col or size_col as z if available.
            z_col = facet_col or size_col or (color_col if color_col and pd.api.types.is_numeric_dtype(df[color_col]) else None)
            if 'facet_col' in kwargs: del kwargs['facet_col']
            if z_col:
                kwargs['z'] = z_col
                fig = px.scatter_3d(**kwargs, opacity=0.7)
            else:
                raise ValueError("3D Scatter requires a third numeric variable (mapped to Color, Size, or Facet).")
        elif chart_type == 'area':
            fig = px.area(**kwargs)
        elif chart_type == 'pie':
            if 'x' in kwargs: kwargs['names'] = kwargs.pop('x')
            if 'y' in kwargs: kwargs['values'] = kwargs.pop('y')
            if 'facet_col' in kwargs: del kwargs['facet_col']
            fig = px.pie(**kwargs, hole=0)
        elif chart_type == 'donut':
            if 'x' in kwargs: kwargs['names'] = kwargs.pop('x')
            if 'y' in kwargs: kwargs['values'] = kwargs.pop('y')
            if 'facet_col' in kwargs: del kwargs['facet_col']
            fig = px.pie(**kwargs, hole=0.45)
        elif chart_type == 'histogram':
            fig = px.histogram(**kwargs, nbins=30, opacity=0.85)
        elif chart_type == 'box':
            fig = px.box(**kwargs)
        elif chart_type == 'violin':
            fig = px.violin(**kwargs, box=True)
        elif chart_type == 'density heatmap':
            fig = px.density_heatmap(**kwargs, color_continuous_scale='YlOrRd')
        else:
            fig = px.bar(**kwargs)
            
        return _apply_theme(fig, height)
    
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Omni-Chart generation failed: {str(e)}", showarrow=False,
                           font=dict(size=14, color='#EF4444'))
        return _apply_theme(fig, height)


def create_correlation_heatmap(df, title="Correlation Matrix"):
    """Create a correlation heatmap for all numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return None
    
    corr = numeric_df.corr()
    
    fig = px.imshow(
        corr,
        title=title,
        color_continuous_scale='RdBu_r',
        aspect='auto',
        zmin=-1, zmax=1,
        text_auto='.2f'
    )
    
    return _apply_theme(fig, height=max(400, len(corr) * 35))


def create_distribution_chart(series, title=None):
    """Create a distribution histogram with KDE overlay."""
    if title is None:
        title = f"Distribution of {series.name}"
    
    tc = _get_theme_colors()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=series.dropna(),
        nbinsx=30,
        marker_color=tc['primary'],
        opacity=0.75,
        name='Count'
    ))
    
    fig.update_layout(title=title, xaxis_title=series.name, yaxis_title='Frequency')
    return _apply_theme(fig, height=300)


def create_kpi_indicator(value, title, reference=None, suffix='', prefix=''):
    """Create a KPI indicator gauge."""
    tc = _get_theme_colors()
    fig = go.Figure(go.Indicator(
        mode="number+delta" if reference else "number",
        value=value,
        title={'text': title, 'font': {'size': 14, 'color': tc['text_secondary']}},
        number={'prefix': prefix, 'suffix': suffix, 'font': {'size': 28, 'color': tc['primary']}},
        delta={'reference': reference, 'relative': True} if reference else None,
    ))
    fig.update_layout(height=150, margin=dict(l=20, r=20, t=50, b=20))
    return _apply_theme(fig, height=150)


def create_time_series(df, date_col, value_col, title=None):
    """Create an interactive time series chart with range slider."""
    if title is None:
        title = f"{value_col} Over Time"
    
    tc = _get_theme_colors()
    fig = px.line(df.sort_values(date_col), x=date_col, y=value_col,
                  title=title, color_discrete_sequence=[tc['primary']])
    
    fig.update_xaxes(rangeslider_visible=True)
    return _apply_theme(fig)


# ── Chart type suggestions based on column types ──
CHART_SUGGESTIONS = {
    'numeric_vs_numeric': {
        'charts': ['Scatter', 'Line', 'Area'],
        'reason': 'Shows relationship and correlation between two continuous variables.'
    },
    'categorical_vs_numeric': {
        'charts': ['Bar', 'Box', 'Violin'],
        'reason': 'Compares numeric distributions across different categories.'
    },
    'single_numeric': {
        'charts': ['Histogram', 'Box'],
        'reason': 'Reveals distribution shape, outliers, and central tendency.'
    },
    'categorical_proportions': {
        'charts': ['Pie', 'Donut', 'Bar'],
        'reason': 'Shows proportional composition across categories.'
    },
    'time_series': {
        'charts': ['Line', 'Area'],
        'reason': 'Reveals trends, seasonality, and patterns over time.'
    },
    'multi_numeric': {
        'charts': ['Heatmap'],
        'reason': 'Reveals correlation patterns across all numeric columns simultaneously.'
    }
}


def suggest_chart_type(df, x_col, y_col=None):
    """Suggest appropriate chart types based on column data types."""
    x_is_numeric = pd.api.types.is_numeric_dtype(df[x_col])
    x_is_datetime = pd.api.types.is_datetime64_any_dtype(df[x_col])
    
    if y_col:
        y_is_numeric = pd.api.types.is_numeric_dtype(df[y_col])
        
        if x_is_datetime or (not x_is_numeric and 'date' in x_col.lower()):
            return CHART_SUGGESTIONS['time_series']
        elif x_is_numeric and y_is_numeric:
            return CHART_SUGGESTIONS['numeric_vs_numeric']
        elif not x_is_numeric and y_is_numeric:
            return CHART_SUGGESTIONS['categorical_vs_numeric']
        else:
            return CHART_SUGGESTIONS['categorical_proportions']
    else:
        if x_is_numeric:
            return CHART_SUGGESTIONS['single_numeric']
        else:
            return CHART_SUGGESTIONS['categorical_proportions']
