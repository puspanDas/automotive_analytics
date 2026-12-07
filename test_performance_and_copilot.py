"""
test_performance_and_copilot.py — Verification suite for multi-user caching,
DuckDB/Parquet utilities, Semaphore(2) guardrails, Ask Your Data SQL copilot,
and Streamlit AppTest smoke test.
"""

import os
import sys
import threading

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import plotly.graph_objects as go

from utils.ask_data_copilot import _process_copilot_prompt, auto_chart, validate_sql
from utils.breeze_engine import detect_anomalies, generate_executive_verdict, run_full_analysis
from utils.chart_builder import create_chart
from utils.data_loader import generate_ev_fleet_data, generate_fleet_telemetry, generate_recall_data, get_column_info
from utils.insight_chat_engine import answer_question, generate_starter_questions
from utils.duckdb_engine import (
    _rewrite_table_ref,
    aggregate_for_chart_duckdb,
    compute_df_hash,
    compute_home_kpis_duckdb,
    compute_numeric_kpis_duckdb,
    ensure_parquet,
    filter_parquet_duckdb,
    get_compute_semaphore,
    get_table_schema,
    register_table,
)
from utils.feather_cache import clear_cache, is_cache_valid, read_feather_cache, write_feather_cache


def test_feather_cache_isolation() -> None:
    df_a = pd.DataFrame({"Model": ["Model 3"], "Range_km": [420]})
    df_b = pd.DataFrame({"Model": ["Leaf"], "Range_km": [280]})
    bytes_a = b"dataset_a_payload_12345"
    bytes_b = b"dataset_b_payload_67890"

    meta_a = write_feather_cache(df_a, bytes_a)
    meta_b = write_feather_cache(df_b, bytes_b)

    assert meta_a["hash"] != meta_b["hash"], "Different payloads must produce distinct cache keys"
    assert meta_a["cache_file"] != meta_b["cache_file"], "Cache files must not collide across users"
    assert is_cache_valid(bytes_a) and is_cache_valid(bytes_b)

    read_a = read_feather_cache(raw_bytes=bytes_a)
    read_b = read_feather_cache(raw_bytes=bytes_b)
    assert read_a is not None and read_a.iloc[0]["Model"] == "Model 3"
    assert read_b is not None and read_b.iloc[0]["Model"] == "Leaf"

    clear_cache(meta_a["hash"])
    assert not is_cache_valid(bytes_a)
    assert is_cache_valid(bytes_b), "Clearing one user's cache must not delete another user's cache"
    clear_cache(meta_b["hash"])


def test_duckdb_engine_and_semaphore() -> None:
    sem1 = get_compute_semaphore()
    sem2 = get_compute_semaphore()
    assert isinstance(sem1, threading.Semaphore)
    assert sem1 is sem2, "Semaphore(2) must be shared via @st.cache_resource"
    assert sem1._value == 2, f"Expected Semaphore(2), got {sem1._value}"

    df = generate_ev_fleet_data(100)
    d_hash = compute_df_hash(df, "ev_test")
    pq_path, returned_hash = ensure_parquet(df, dataset_name="ev_test", dataset_hash=d_hash)
    assert returned_hash == d_hash
    assert pq_path is not None and os.path.exists(pq_path), "Parquet cache file should exist"

    schema = get_table_schema(df, parquet_path=pq_path)
    assert schema["row_count"] == 100
    assert len(schema["columns"]) == len(df.columns)
    assert len(schema["sample_rows"]) == 3

    rewritten = _rewrite_table_ref("SELECT Model, AVG(Range_km) FROM dataset WHERE Model != 'dataset'", "dataset", pq_path)
    assert "read_parquet(" in rewritten
    assert "'dataset'" in rewritten, "String literals must not be rewritten"

    kpis = compute_home_kpis_duckdb(
        pq_path, d_hash, tuple(df.columns), ("Range_km",), ("Model",), _df_fallback=df
    )
    assert kpis["rows"] == 100

    num_kpis = compute_numeric_kpis_duckdb(pq_path, d_hash, ("Range_km", "Battery_Health_Pct"), _df_fallback=df)
    assert len(num_kpis) == 2

    agg_df = aggregate_for_chart_duckdb(pq_path, d_hash, "Model", "Range_km", agg="Mean", _df_fallback=df)
    assert not agg_df.empty and "Range_km" in agg_df.columns

    filt_df = filter_parquet_duckdb(
        pq_path,
        d_hash,
        numeric_filters=(("Battery_Health_Pct", 85.0, 100.0),),
        _df_fallback=df,
    )
    assert len(filt_df) <= len(df) and (filt_df["Battery_Health_Pct"] >= 85.0).all()

    col_info = get_column_info(df)
    assert len(col_info) == len(df.columns)


def test_sql_validator() -> None:
    blocked_cases = [
        "DROP TABLE dataset",
        "DELETE FROM dataset WHERE 1=1",
        "UPDATE dataset SET Range_km = 0",
        "INSERT INTO dataset VALUES (1)",
        "ALTER TABLE dataset ADD COLUMN x INT",
        "ATTACH 'evil.db' AS evil",
        "COPY dataset TO 'out.csv'",
        "SELECT * FROM dataset; DROP TABLE dataset",
        "/* DROP */ DELETE FROM dataset",
        "PRAGMA version",
        "",
    ]
    for bad in blocked_cases:
        ok, msg = validate_sql(bad)
        assert not ok, f"Should have blocked SQL: {bad!r} (got ok=True, {msg})"

    ok, q1 = validate_sql("```sql\nSELECT Model, AVG(Range_km) AS avg_range FROM dataset GROUP BY Model;\n```")
    assert ok and q1.endswith("LIMIT 500"), f"Expected LIMIT 500 appended, got: {q1}"

    ok, q2 = validate_sql("SELECT * FROM dataset LIMIT 5000")
    assert ok and q2.endswith("LIMIT 500"), f"Expected LIMIT clamped to 500, got: {q2}"

    ok, q3 = validate_sql("SELECT * FROM dataset LIMIT 25")
    assert ok and q3.endswith("LIMIT 25"), f"Expected LIMIT 25 preserved, got: {q3}"

    ok, q4 = validate_sql("SELECT * FROM dataset WHERE Status = 'updated'")
    assert ok, f"Quoted literal 'updated' should be allowed, got: {q4}"

    ok, q5 = validate_sql("WITH top AS (SELECT Model, Range_km FROM dataset) SELECT * FROM top")
    assert ok and q5.endswith("LIMIT 500")


def test_auto_chart_and_breeze_semaphore() -> None:
    cat_df = pd.DataFrame({"Model": ["Model 3", "Leaf", "Ioniq 5"], "Avg_Range": [430.0, 290.0, 460.0]})
    fig_bar = auto_chart(cat_df, "Average range by model")
    assert isinstance(fig_bar, go.Figure)

    date_df = pd.DataFrame({"Last_Service_Date": ["2024-01-01", "2024-02-01", "2024-03-01"], "Avg_Health": [95.0, 94.0, 92.5]})
    fig_line = auto_chart(date_df, "Health over time")
    assert isinstance(fig_line, go.Figure)

    num_df = pd.DataFrame({"Mileage_km": [10000, 20000, 30000], "Battery_Health_Pct": [97.0, 94.0, 91.0]})
    fig_scatter = auto_chart(num_df, "Mileage vs Health")
    assert isinstance(fig_scatter, go.Figure)

    assert auto_chart(pd.DataFrame({"OnlyOne": [1, 2]}), "Single col") is None

    df = generate_ev_fleet_data(120)
    full = run_full_analysis(df, target_col="Range_km", is_automotive_data=True)
    assert full["data_quality"]["overall"] > 0
    assert full["verdict"]["status"] == "success"

    anom = detect_anomalies(df, is_automotive_data=True)
    assert "count" in anom
    verdict = generate_executive_verdict(df, "Range_km")
    assert verdict["status"] == "success"

    fig = create_chart(df, "Bar", "Model", "Range_km", agg="Mean")
    assert isinstance(fig, go.Figure)


def test_zero_llm_insight_chat() -> None:
    ev = generate_ev_fleet_data(200)
    pq_ev, _ = register_table(ev, dataset_name="ev_test")

    starters = generate_starter_questions(ev)
    assert len(starters) >= 4

    queries = [
        ("summarize dataset", "summary"),
        ("What stands out in this dataset?", "standout"),
        ("What drives Range_km?", "drivers"),
        ("Find anomalies and outliers", "anomalies"),
        ("What correlates with Range_km?", "correlations"),
        ("Average Battery_Health_Pct by Model", "group_agg"),
        ("Top 5 by Range_km", "top_bottom"),
        ("Show Tesla Model 3 vehicles in Cold climate", "filter_lookup"),
        ("Vehicles with Battery_Health_Pct below 80", "filter_lookup"),
        ("Distribution of Mileage_km", "distribution"),
        ("Trend of Range_km over Last_Service_Date", "trend"),
    ]
    for q, expected_intent in queries:
        res = answer_question(q, ev, parquet_path=pq_ev, dataset_name="ev_test")
        assert res["intent"] == expected_intent, f"Query {q!r} expected {expected_intent}, got {res['intent']}"
        assert res["answer"], f"Empty answer for {q!r}"

    rec = generate_recall_data(150)
    pq_rec, _ = register_table(rec, dataset_name="recall_test")
    r_rec = _process_copilot_prompt("Total Repair_Cost_USD by Manufacturer", rec, pq_rec, "recall_test", False, None, None)
    assert "Manufacturer" in (r_rec["sql"] or "") and isinstance(r_rec["figure"], go.Figure)

    tel = generate_fleet_telemetry(150)
    pq_tel, _ = register_table(tel, dataset_name="tel_test")
    r_tel = _process_copilot_prompt(
        "SELECT Fuel_Type, AVG(CO2_Emissions_g_per_km) AS avg_co2 FROM dataset GROUP BY Fuel_Type",
        tel,
        pq_tel,
        "tel_test",
        False,
        None,
        None,
    )
    assert len(r_tel["dataframe"]) > 0 and isinstance(r_tel["figure"], go.Figure)


def test_nullable_masked_dtypes() -> None:
    """Ensure Pandas 3.x / Python 3.14 nullable masked dtypes never crash schema or insight chat."""
    n = 40
    masked_df = pd.DataFrame({
        "int_masked": pd.Series(([10, 20, pd.NA, 40] * (n // 4)), dtype="Int64"),
        "float_masked": pd.Series(([1.5, pd.NA, 3.5, 4.5] * (n // 4)), dtype="Float64"),
        "bool_masked": pd.Series(([True, False, pd.NA, True] * (n // 4)), dtype="boolean"),
        "cat_col": pd.Categorical((["EV", "Hybrid", None, "ICE"] * (n // 4))),
        "arrow_str": pd.Series((["A", None, "B", "A"] * (n // 4)), dtype="string[pyarrow]"),
        "dt_col": pd.to_datetime(["2025-01-01", None, "2025-01-03", "2025-01-04"] * (n // 4)),
    })
    schema = get_table_schema(masked_df)
    assert schema["row_count"] == n
    assert len(schema["sample_rows"]) == 3
    assert schema["sample_rows"][1]["arrow_str"] == "NULL"
    assert schema["sample_rows"][2]["int_masked"] == "NULL"
    assert schema["sample_rows"][2]["bool_masked"] == "NULL"
    assert schema["sample_rows"][1]["dt_col"] == "NULL"

    pq_masked, _ = register_table(masked_df, dataset_name="masked_test")
    res_drivers = answer_question(
        "What drives float_masked?",
        masked_df,
        parquet_path=pq_masked,
        dataset_name="masked_test",
    )
    assert res_drivers["intent"] == "drivers"
    assert res_drivers["answer"]


def test_streamlit_apptest() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception, f"app.py initial render raised exception: {at.exception}"

    # Click first sample dataset 'Load' button in sidebar
    load_buttons = [b for b in at.sidebar.button if b.key and b.key.startswith("load_")]
    assert load_buttons, "Expected sample dataset Load buttons in sidebar"
    load_buttons[0].click().run()
    assert not at.exception, f"app.py after sample load raised exception: {at.exception}"
    assert at.session_state["df"] is not None
    assert at.session_state["parquet_path"] is not None
    assert at.session_state["dataset_hash"] is not None

    # Submit a direct read-only SQL query in the Ask Your Data Copilot tab
    assert len(at.chat_input) == 1, "Expected chat_input inside Ask Your Data tab"
    at.chat_input[0].set_value(
        "SELECT Model, AVG(Battery_Health_Pct) AS avg_health FROM dataset GROUP BY Model"
    ).run()
    assert not at.exception, f"Copilot SQL query raised exception: {at.exception}"
    history = at.session_state["copilot_history_home"]
    assert len(history) == 2 and "Returned" in history[-1]["content"]
    assert isinstance(history[-1]["figure"], go.Figure)


if __name__ == "__main__":
    for fn in (
        test_feather_cache_isolation,
        test_duckdb_engine_and_semaphore,
        test_sql_validator,
        test_auto_chart_and_breeze_semaphore,
        test_zero_llm_insight_chat,
        test_nullable_masked_dtypes,
    ):
        fn()
        print(f"✅ PASS: {fn.__name__}")
    print("\nAll performance & copilot verification tests passed!")
