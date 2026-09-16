from .vice_master_data import prep_data_for_forecasting, prep_schema_for_chat
from .vice_master_forecasting import run_forecasting
from .vice_master_chat import run_chat
from .vice_master_ml import run_ml

def run_forecasting_pipeline(df, target_col, modifier_col, adjustment_pct):
    """The Head Master orchestrating the forecasting feature."""
    # 1. Data Prep
    X, y, cleaned_df = prep_data_for_forecasting(df, target_col, modifier_col)
    
    # 2. Forecasting & Plotting
    results = run_forecasting(X, y, target_col, modifier_col, adjustment_pct)
    
    return results

def run_chat_pipeline(df, user_question, api_key, model_mode="Gemini", local_url=""):
    """The Head Master orchestrating the LLM data chat feature."""
    schema_text = prep_schema_for_chat(df)
    answer = run_chat(schema_text, user_question, api_key, model_mode, local_url)
    return answer

def run_ml_pipeline(df, target_col, feature_cols, algorithm,
                    problem_type=None, test_size=0.2, hyperparams=None):
    """The Head Master orchestrating the ML Playground feature."""
    return run_ml(
        df, target_col, feature_cols, algorithm,
        problem_type_override=problem_type,
        test_size=test_size,
        hyperparams=hyperparams,
    )

