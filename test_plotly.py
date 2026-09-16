import pandas as pd
import plotly.express as px

df = pd.DataFrame({'cat': ['A', 'B', 'A', 'B'], 'num': [1, 2, 3, 4]})
try:
    fig = px.box(df, x='cat', y='num', color='cat', title="num by cat")
    print("Plotly success")
except Exception as e:
    print(f"Plotly error: {e}")
