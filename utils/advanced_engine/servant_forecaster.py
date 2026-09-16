import numpy as np

def generate_forecast(model, X_original, adjustment_pct):
    """Generates future predictions based on percentage adjustment of X."""
    # Adjust X by the percentage
    factor = 1.0 + (adjustment_pct / 100.0)
    X_adjusted = X_original * factor
    
    # Predict new y
    y_pred = model.predict(X_adjusted)
    return X_adjusted, y_pred
