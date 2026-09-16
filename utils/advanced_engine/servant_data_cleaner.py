import pandas as pd

def clean_data_for_forecasting(df, target_col, modifier_col):
    """Removes nulls from target and modifier columns."""
    cleaned_df = df.dropna(subset=[target_col, modifier_col]).copy()
    return cleaned_df
