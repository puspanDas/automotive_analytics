import pandas as pd
import numpy as np

def extract_features_and_target(df, target_col, modifier_col):
    """Extracts X (modifier) and y (target). Returns numpy arrays."""
    # Only keep numeric columns
    if not pd.api.types.is_numeric_dtype(df[target_col]) or not pd.api.types.is_numeric_dtype(df[modifier_col]):
        raise ValueError("Both Target and Modifier columns must be numeric.")
    
    X = df[[modifier_col]].values
    y = df[target_col].values
    return X, y
