from .servant_data_cleaner import clean_data_for_forecasting
from .servant_feature_selector import extract_features_and_target
from .servant_schema_extractor import extract_schema

def prep_data_for_forecasting(df, target_col, modifier_col):
    """Vice master controlling data prep servants."""
    cleaned_df = clean_data_for_forecasting(df, target_col, modifier_col)
    X, y = extract_features_and_target(cleaned_df, target_col, modifier_col)
    return X, y, cleaned_df

def prep_schema_for_chat(df):
    """Extracts lightweight schema for LLM context."""
    return extract_schema(df)
