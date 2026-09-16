"""
test_chunk_cache_integration.py -- Verify Chunk Engine + CacheGuardian Integration

Tests:
  1. chunk_engine: all 5 functions
  2. CacheGuardian: cache write/read, crash protection, auto-cleanup
  3. data_loader: load_uploaded_file_chunked with both modes
  4. Integration: CacheGuardian wrapping chunk_engine operations
"""

import os
import sys
import time
import io
import tempfile
import traceback

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

PASS = 0
FAIL = 0
ERRORS = []


def test(name, condition, detail=""):
    global PASS, FAIL, ERRORS
    if condition:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        ERRORS.append(f"{name}: {detail}")
        print(f"  ❌ {name} — {detail}")


def section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


# ══════════════════════════════════════════════════════
# Generate test CSV data of various sizes
# ══════════════════════════════════════════════════════

def make_csv_bytes(n_rows=1000, n_cols=10):
    """Generate a CSV as raw bytes for testing."""
    np.random.seed(42)
    data = {f"col_{i}": np.random.randn(n_rows) for i in range(n_cols)}
    data["category"] = np.random.choice(["A", "B", "C", "D"], n_rows)
    data["id"] = range(n_rows)
    df = pd.DataFrame(data)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue(), df


# ══════════════════════════════════════════════════════
# TEST 1: chunk_engine functions
# ══════════════════════════════════════════════════════

section("1. CHUNK ENGINE — Core Functions")

from utils import chunk_engine

# Generate small test data
small_csv, small_df = make_csv_bytes(500, 5)
large_csv, large_df = make_csv_bytes(5000, 15)

# get_file_size_mb
size_mb = chunk_engine.get_file_size_mb(small_csv)
test("get_file_size_mb returns float > 0", isinstance(size_mb, float) and size_mb > 0, f"got {size_mb}")

# is_large_file — small
test("is_large_file(small) = False", not chunk_engine.is_large_file(small_csv), "expected False")

# is_large_file — custom threshold
test("is_large_file(threshold=0.001) = True", chunk_engine.is_large_file(small_csv, threshold_mb=0.001), "expected True with tiny threshold")

# estimate_memory_mb
est = chunk_engine.estimate_memory_mb(small_csv)
test("estimate_memory_mb returns ~2.5x file size", abs(est - size_mb * 2.5) < 0.5, f"got {est}, expected ~{size_mb*2.5:.1f}")

# load_csv_full
df_full, meta_full = chunk_engine.load_csv_full(small_csv)
test("load_csv_full returns DataFrame", isinstance(df_full, pd.DataFrame), f"got {type(df_full)}")
test("load_csv_full row count matches", len(df_full) == 500, f"got {len(df_full)}")
test("load_csv_full metadata has 'strategy'", meta_full.get('strategy') == 'full_load', f"got {meta_full.get('strategy')}")
test("load_csv_full metadata sampled=False", meta_full.get('sampled') == False, f"got {meta_full.get('sampled')}")

# load_csv_chunked — when data fits in sample_size, should full-load
df_chunk, meta_chunk = chunk_engine.load_csv_chunked(small_csv, sample_size=200_000)
test("load_csv_chunked(small) returns DataFrame", isinstance(df_chunk, pd.DataFrame))
test("load_csv_chunked(small) loads all rows", len(df_chunk) == 500, f"got {len(df_chunk)}")
test("load_csv_chunked(small) strategy=full_load", meta_chunk.get('strategy') == 'full_load', f"got {meta_chunk.get('strategy')}")

# load_csv_chunked — force sampling with tiny sample_size
df_sampled, meta_sampled = chunk_engine.load_csv_chunked(large_csv, sample_size=500)
test("load_csv_chunked(forced sample) returns DataFrame", isinstance(df_sampled, pd.DataFrame))
test("load_csv_chunked(forced sample) rows <= sample_size", len(df_sampled) <= 600, f"got {len(df_sampled)} (expected <=600)")
test("load_csv_chunked(forced sample) strategy=chunked_sample", meta_sampled.get('strategy') == 'chunked_sample', f"got {meta_sampled.get('strategy')}")
test("load_csv_chunked(forced sample) sampled=True", meta_sampled.get('sampled') == True)
test("load_csv_chunked metadata has total_rows", meta_sampled.get('total_rows', 0) > 0, f"got {meta_sampled.get('total_rows')}")
test("load_csv_chunked metadata has file_size_mb", meta_sampled.get('file_size_mb', 0) > 0)


# ══════════════════════════════════════════════════════
# TEST 2: CacheGuardian — Core Operations
# ══════════════════════════════════════════════════════

section("2. CACHEGUARDIAN — Cache & Crash Protection")

from utils.cache_guardian import guardian, CacheGuardian, CACHE_DIR

# Engine loaded
test("CacheGuardian initialized", guardian is not None)
test("CacheGuardian has engine", hasattr(guardian, 'engine'))
engine_type = "C++ Native" if guardian.using_native else "Python Fallback"
print(f"     ℹ️  Engine: {engine_type}")

# safe_run — basic function
def add_numbers(a, b):
    return a + b

result = guardian.safe_run("test_add", add_numbers, 3, 7, use_cache=False)
test("safe_run basic function returns correct result", result == 10, f"got {result}")

# safe_run — with caching
def slow_analysis(df):
    return {"mean": df.select_dtypes(include='number').mean().to_dict(), "rows": len(df)}

result1 = guardian.safe_run("test_analysis", slow_analysis, small_df, use_cache=True)
test("safe_run cached analysis returns dict", isinstance(result1, dict), f"got {type(result1)}")
test("safe_run result has 'rows'", result1.get('rows') == 500, f"got {result1.get('rows')}")

# Verify cache hit
result2 = guardian.safe_run("test_analysis", slow_analysis, small_df, use_cache=True)
test("safe_run cache HIT returns same result", result1 == result2, "cache miss or different result")

# safe_run — crash protection (exception in function)
def crashing_function(x):
    raise ValueError("Intentional test crash")

result_crash = guardian.safe_run("test_crash", crashing_function, 42, use_cache=False)
test("safe_run catches crash", isinstance(result_crash, dict) and result_crash.get('_guardian_error') == True)
test("safe_run crash has error type", result_crash.get('type') == 'ValueError', f"got {result_crash.get('type')}")

# Cache stats
stats = guardian.get_cache_stats()
test("get_cache_stats returns dict", isinstance(stats, dict))
test("cache stats has 'entries'", 'entries' in stats and stats['entries'] >= 0, f"got {stats}")
test("cache stats has 'engine'", 'engine' in stats)
print(f"     ℹ️  Cache stats: {stats}")

# Heartbeat
hb_result = guardian.engine.write_heartbeat()
test("Heartbeat write succeeds", hb_result == 0, f"got return code {hb_result}")

hb_check = guardian.engine.check_heartbeat(max_stale_seconds=30)
test("Heartbeat check (fresh) returns 0", hb_check == 0, f"got {hb_check}")

# Memory check
mem = guardian.engine.get_memory_mb()
test("Memory reading returns valid MB", mem > 0, f"got {mem}")
print(f"     ℹ️  Current process memory: {mem:.1f} MB")


# ══════════════════════════════════════════════════════
# TEST 3: CacheGuardian — Auto-Cleanup
# ══════════════════════════════════════════════════════

section("3. CACHEGUARDIAN — Auto-Cleanup Logic")

import pickle

# Create a fake old cache file
fake_old_cache = CACHE_DIR / "test_old_file.cgrd"
try:
    # Write a dummy file
    fake_data = pickle.dumps({"test": True})
    if guardian.using_native:
        guardian.engine.write_cache(str(fake_old_cache), "test_old", fake_data)
    else:
        guardian.engine.write_cache(str(fake_old_cache), "test_old", fake_data)
    
    test("Created test cache file", fake_old_cache.exists())

    # Backdate the file modification time to 2 hours ago
    old_time = time.time() - 7200  # 2 hours ago
    os.utime(str(fake_old_cache), (old_time, old_time))
    
    file_age = time.time() - fake_old_cache.stat().st_mtime
    test("Test file backdated to >1 hour", file_age > 3600, f"age={file_age:.0f}s")

    # Run cleanup manually
    guardian._cleanup_old_cache()
    
    test("Auto-cleanup deleted old cache file", not fake_old_cache.exists(), "file still exists")

except Exception as e:
    test("Auto-cleanup test", False, f"exception: {e}")

# Create a fresh cache file — should NOT be deleted
fake_fresh_cache = CACHE_DIR / "test_fresh_file.cgrd"
try:
    fake_data = pickle.dumps({"fresh": True})
    guardian.engine.write_cache(str(fake_fresh_cache), "test_fresh", fake_data)
    test("Created fresh cache file", fake_fresh_cache.exists())

    # Run cleanup
    guardian._cleanup_old_cache()
    
    test("Auto-cleanup preserves fresh cache file", fake_fresh_cache.exists(), "fresh file was deleted!")

    # Clean up test file
    if fake_fresh_cache.exists():
        fake_fresh_cache.unlink()
except Exception as e:
    test("Fresh file preservation test", False, f"exception: {e}")


# ══════════════════════════════════════════════════════
# TEST 4: data_loader — load_uploaded_file_chunked
# ══════════════════════════════════════════════════════

section("4. DATA LOADER — load_uploaded_file_chunked")

# We need to test without Streamlit running, so we mock st.error
import unittest.mock
with unittest.mock.patch('streamlit.error'):
    from utils.data_loader import load_uploaded_file_chunked

    # Chunk mode on small CSV
    df_c, meta_c = load_uploaded_file_chunked(small_csv, "test_data.csv", mode='chunk')
    test("load_uploaded_file_chunked(chunk) returns DataFrame", isinstance(df_c, pd.DataFrame))
    test("load_uploaded_file_chunked(chunk) correct rows", len(df_c) == 500, f"got {len(df_c)}")
    test("load_uploaded_file_chunked(chunk) has metadata", isinstance(meta_c, dict))
    test("metadata has total_rows", 'total_rows' in meta_c, f"keys: {list(meta_c.keys())}")
    test("metadata has strategy", 'strategy' in meta_c)

    # Full mode on small CSV
    df_f, meta_f = load_uploaded_file_chunked(small_csv, "test_data.csv", mode='full')
    test("load_uploaded_file_chunked(full) returns DataFrame", isinstance(df_f, pd.DataFrame))
    test("load_uploaded_file_chunked(full) correct rows", len(df_f) == 500, f"got {len(df_f)}")
    test("full mode strategy=full_load", meta_f.get('strategy') == 'full_load')

    # Unsupported format
    df_bad, meta_bad = load_uploaded_file_chunked(b"some data", "test.txt", mode='chunk')
    test("Unsupported format returns None", df_bad is None and meta_bad is None)

    # JSON format (non-CSV goes through full load path)
    json_data = small_df.head(10).to_json().encode('utf-8')
    df_j, meta_j = load_uploaded_file_chunked(json_data, "test.json", mode='chunk')
    test("JSON file loads via full path", isinstance(df_j, pd.DataFrame), f"got {type(df_j)}")
    test("JSON metadata strategy=full_load", meta_j.get('strategy') == 'full_load')


# ══════════════════════════════════════════════════════
# TEST 5: Integration — CacheGuardian + Chunk Engine
# ══════════════════════════════════════════════════════

section("5. INTEGRATION — CacheGuardian wrapping Chunk Engine")

# Simulate the full pipeline: chunk_engine.load_csv_chunked wrapped in guardian.safe_run
def chunked_pipeline(raw_bytes):
    df, meta = chunk_engine.load_csv_chunked(raw_bytes, sample_size=200)
    return {"df_shape": df.shape, "meta": meta}

result = guardian.safe_run("integration_chunk_load", chunked_pipeline, large_csv, use_cache=True)
test("Integration: safe_run(chunk pipeline) succeeds", isinstance(result, dict) and '_guardian_error' not in result)
test("Integration: result has df_shape", 'df_shape' in result, f"keys: {list(result.keys())}")
test("Integration: result has meta", 'meta' in result)

if 'df_shape' in result:
    rows, cols = result['df_shape']
    test(f"Integration: sampled rows <= 300", rows <= 300, f"got {rows}")
    print(f"     ℹ️  Pipeline result: {rows} rows × {cols} cols")

# Cache hit on same data
result2 = guardian.safe_run("integration_chunk_load", chunked_pipeline, large_csv, use_cache=True)
test("Integration: cache HIT returns same result", result == result2)


# ══════════════════════════════════════════════════════
# TEST 6: Streamlit Config
# ══════════════════════════════════════════════════════

section("6. STREAMLIT CONFIG — Upload Limits")

config_path = os.path.join(os.path.dirname(__file__), '.streamlit', 'config.toml')
with open(config_path, 'r') as f:
    config_text = f.read()

test("maxUploadSize = 4000", "maxUploadSize = 4000" in config_text, "not found in config.toml")
test("maxMessageSize = 4000", "maxMessageSize = 4000" in config_text, "not found in config.toml")


# ══════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════

section("RESULTS")
total = PASS + FAIL
print(f"\n  Total: {total} tests")
print(f"  ✅ Passed: {PASS}")
print(f"  ❌ Failed: {FAIL}")

if ERRORS:
    print(f"\n  Failed tests:")
    for e in ERRORS:
        print(f"    • {e}")

print(f"\n{'═'*60}")
if FAIL == 0:
    print("  🎉 ALL TESTS PASSED — Cache engine + chunk engine working correctly!")
else:
    print(f"  ⚠️  {FAIL} test(s) failed. Review errors above.")
print(f"{'═'*60}\n")

# Cleanup
guardian.clear_cache()
