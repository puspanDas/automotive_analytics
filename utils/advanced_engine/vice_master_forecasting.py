from .servant_model_trainer import train_linear_model
from .servant_forecaster import generate_forecast
from .servant_plotter import plot_forecast

def run_forecasting(X, y, target_col, modifier_col, adjustment_pct):
    """Vice master controlling the forecasting servants."""
    # Train
    model, r2_score = train_linear_model(X, y)
    
    # Forecast
    X_adj, y_pred = generate_forecast(model, X, adjustment_pct)
    
    # Plot
    fig = plot_forecast(X, y, X_adj, y_pred, target_col, modifier_col, r2_score)
    
    return {
        'model': model,
        'r2_score': r2_score,
        'figure': fig,
        'mean_original': y.mean(),
        'mean_forecast': y_pred.mean()
    }
