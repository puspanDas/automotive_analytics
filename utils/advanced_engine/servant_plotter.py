import plotly.graph_objects as go
import sys
import os

# Ensure the parent utils folder is in path for chart_builder
try:
    from utils.chart_builder import _apply_theme, _get_theme_colors
except ImportError:
    # Add root to sys path and try again
    root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if root_path not in sys.path:
        sys.path.insert(0, root_path)
    try:
        from utils.chart_builder import _apply_theme, _get_theme_colors
    except ImportError:
        def _apply_theme(fig, height=450): return fig
        def _get_theme_colors():
            return {'primary': '#F59E0B', 'secondary': '#3B82F6', 'success': '#10B981',
                    'danger': '#EF4444', 'purple': '#8B5CF6', 'text': '#E2E8F0',
                    'text_secondary': '#94A3B8', 'bg_primary': '#0B0D14',
                    'bg_secondary': '#121520', 'primary_glow': 'rgba(245, 158, 11, 0.35)'}

def plot_forecast(X_orig, y_orig, X_adj, y_pred, target_col, modifier_col, r2_score):
    """Plots the original data and the forecasted trendline."""
    tc = _get_theme_colors()
    fig = go.Figure()
    
    # Original Data Scatter
    fig.add_trace(go.Scatter(
        x=X_orig.flatten(), y=y_orig, 
        mode='markers', 
        name='Historical Data',
        marker=dict(color=tc['secondary'], opacity=0.6)
    ))
    
    # Forecasted Trendline
    # Sort for smooth line
    sort_idx = X_adj.flatten().argsort()
    fig.add_trace(go.Scatter(
        x=X_adj.flatten()[sort_idx], y=y_pred[sort_idx], 
        mode='lines', 
        name='Forecasted Trend',
        line=dict(color=tc['primary'], width=3, dash='dash')
    ))
    
    fig.update_layout(
        title=f"What-If Forecast: {target_col} based on {modifier_col} (R² = {r2_score:.2f})",
        xaxis_title=modifier_col,
        yaxis_title=target_col
    )
    
    return _apply_theme(fig)
