import pandas as pd

def extract_schema(df):
    """Extracts a lightweight schema and data summary for the LLM."""
    schema = []
    schema.append(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    schema.append("Columns and Types:")
    for col in df.columns:
        dtype = str(df[col].dtype)
        unique = df[col].nunique()
        if pd.api.types.is_numeric_dtype(df[col]):
            schema.append(f"- {col} ({dtype}): Numeric, mean={df[col].mean():.2f}, min={df[col].min()}, max={df[col].max()}")
        else:
            sample = df[col].dropna().unique()[:3]
            schema.append(f"- {col} ({dtype}): Categorical, {unique} unique values. Examples: {list(sample)}")
    return "\n".join(schema)
