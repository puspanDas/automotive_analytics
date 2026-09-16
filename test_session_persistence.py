"""
test_session_persistence.py — Automated Tests for Project Save/Load Feature

Tests:
1. DataFrame serialization round-trip (Feather)
2. Full session packaging and restoration (.aaproj)
3. Project listing, auto-save, and deletion
4. Resilience against corrupted project files
5. Dirty-flag tracking
"""

import os
import sys
import json
import shutil
import zipfile
import tempfile

import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.session_manager import (
    _df_to_feather_bytes,
    _feather_bytes_to_df,
    _make_json_safe,
    _package_session_state,
    _restore_session_state,
    _sanitize_project_name,
    save_project_to_disk,
    load_project_from_disk,
    export_project_bytes,
    load_project_from_bytes,
    list_saved_projects,
    delete_saved_project,
    get_last_saved_session,
    auto_save_snapshot,
    track_change,
    is_dirty,
    clear_dirty,
    SAVED_PROJECTS_DIR,
    AUTOSAVE_FILE,
)


# ── Mock Streamlit session_state for testing ──
class MockSessionState(dict):
    """Minimal mock for st.session_state in non-Streamlit test context."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'MockSessionState' has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        del self[key]

    def get(self, key, default=None):
        return super().get(key, default)


def _setup_mock_session():
    """Patch streamlit.session_state with a mock dict for testing."""
    import streamlit as st
    mock = MockSessionState()
    st.session_state = mock
    return mock


# ═══════════════════════════════════════════════════════
# TEST HELPERS
# ═══════════════════════════════════════════════════════

def _make_test_df():
    """Create a sample automotive DataFrame for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'vehicle_id': [f'VH-{i:04d}' for i in range(100)],
        'make': np.random.choice(['Toyota', 'Honda', 'Ford', 'BMW', 'Tesla'], 100),
        'model_year': np.random.randint(2015, 2025, 100),
        'mileage_km': np.random.uniform(5000, 150000, 100).round(1),
        'fuel_efficiency_mpg': np.random.uniform(20, 55, 100).round(2),
        'battery_health_pct': np.random.uniform(70, 100, 100).round(1),
        'price_usd': np.random.uniform(15000, 85000, 100).round(0),
        'is_electric': np.random.choice([True, False], 100),
        'last_service_date': pd.date_range('2023-01-01', periods=100, freq='3D'),
    })


passed = 0
failed = 0
errors = []


def run_test(name, test_fn):
    """Run a single test and track pass/fail."""
    global passed, failed
    try:
        test_fn()
        passed += 1
        print(f"  PASS {name}")
    except Exception as e:
        failed += 1
        errors.append((name, str(e)))
        print(f"  FAIL {name}: {e}")


# ═══════════════════════════════════════════════════════
# TEST CASES
# ═══════════════════════════════════════════════════════

def test_feather_round_trip():
    """Test DataFrame → Feather bytes → DataFrame round-trip."""
    df = _make_test_df()
    feather_bytes = _df_to_feather_bytes(df)
    assert isinstance(feather_bytes, bytes), "Feather bytes should be bytes"
    assert len(feather_bytes) > 0, "Feather bytes should not be empty"

    df_restored = _feather_bytes_to_df(feather_bytes)
    assert df.shape == df_restored.shape, f"Shape mismatch: {df.shape} vs {df_restored.shape}"
    assert list(df.columns) == list(df_restored.columns), "Column mismatch"
    # Check numeric columns preserve values
    assert np.allclose(df['mileage_km'].values, df_restored['mileage_km'].values), "Numeric values lost"
    # Check categorical columns
    assert list(df['make'].values) == list(df_restored['make'].values), "Categorical values lost"


def test_feather_type_preservation():
    """Test that all dtypes survive the Feather round-trip."""
    df = _make_test_df()
    feather_bytes = _df_to_feather_bytes(df)
    df_restored = _feather_bytes_to_df(feather_bytes)

    for col in df.columns:
        orig_kind = df[col].dtype.kind
        rest_kind = df_restored[col].dtype.kind
        # Allow minor type promotions (e.g., int32 → int64)
        assert orig_kind == rest_kind or (orig_kind in 'iu' and rest_kind in 'iu'), \
            f"Type mismatch for '{col}': {df[col].dtype} → {df_restored[col].dtype}"


def test_json_safe_conversion():
    """Test _make_json_safe handles numpy, pandas, and nested types."""
    import numpy as np

    assert _make_json_safe(np.int64(42)) == 42
    assert _make_json_safe(np.float32(3.14)) == float(np.float32(3.14))
    assert _make_json_safe(np.bool_(True)) is True
    assert _make_json_safe(np.array([1, 2, 3])) == [1, 2, 3]
    assert _make_json_safe({'a': np.int64(1)}) == {'a': 1}
    assert _make_json_safe([np.float64(1.0), 'hello']) == [1.0, 'hello']
    assert _make_json_safe(None) is None


def test_sanitize_project_name():
    """Test project name sanitization."""
    assert _sanitize_project_name("My Project") == "My Project"
    assert _sanitize_project_name("test/file\\name") == "test_file_name"
    assert _sanitize_project_name("   ") == "untitled_project"
    assert _sanitize_project_name("data<>pipe|col") == "data__pipe_col"


def test_full_session_package_restore():
    """Test complete session packaging and restoration."""
    mock = _setup_mock_session()

    # Populate session state
    df = _make_test_df()
    mock['df'] = df
    mock['original_df'] = df.copy()
    mock['dataset_name'] = 'test_automotive.csv'
    mock['cleaning_applied'] = True
    mock['is_automotive_data'] = True
    mock['chunk_mode'] = False
    mock['chunk_metadata'] = None
    mock['chart_configs'] = [
        {'x_col': 'make', 'y_col': 'price_usd', 'chart_type': 'Bar'},
        {'x_col': 'model_year', 'y_col': 'fuel_efficiency_mpg', 'chart_type': 'Scatter'},
    ]
    mock['custom_mapping'] = {'fuel_col': 'fuel_efficiency_mpg', 'price_col': 'price_usd'}
    mock['chat_history'] = [
        {"role": "user", "content": "What's the average fuel efficiency?"},
        {"role": "assistant", "content": "The average is 37.5 MPG."},
    ]

    # Package
    archive = _package_session_state()
    assert isinstance(archive, bytes), "Archive should be bytes"
    assert len(archive) > 100, "Archive seems too small"

    # Verify ZIP structure
    import io
    with zipfile.ZipFile(io.BytesIO(archive), 'r') as zf:
        names = zf.namelist()
        assert 'df.feather' in names, "Missing df.feather"
        assert 'original_df.feather' in names, "Missing original_df.feather"
        assert 'config.json' in names, "Missing config.json"
        assert 'meta.json' in names, "Missing meta.json"

        # Check metadata
        meta = json.loads(zf.read("meta.json"))
        assert meta['dataset_name'] == 'test_automotive.csv'
        assert meta['rows'] == 100
        assert meta['columns'] == 9
        assert meta['cleaning_applied'] is True

        # Check config
        config = json.loads(zf.read("config.json"))
        assert config['dataset_name'] == 'test_automotive.csv'
        assert len(config['chart_configs']) == 2
        assert config['custom_mapping']['fuel_col'] == 'fuel_efficiency_mpg'
        assert len(config['chat_history']) == 2

    # Clear session and restore
    for key in list(mock.keys()):
        del mock[key]

    success = _restore_session_state(archive)
    assert success, "Restore should succeed"
    assert mock['dataset_name'] == 'test_automotive.csv'
    assert mock['df'].shape == (100, 9)
    assert len(mock['chart_configs']) == 2
    assert mock['custom_mapping']['fuel_col'] == 'fuel_efficiency_mpg'
    assert len(mock['chat_history']) == 2
    assert mock.get('_is_dirty') is False


def test_save_and_load_from_disk():
    """Test saving to disk and loading back."""
    mock = _setup_mock_session()

    df = _make_test_df()
    mock['df'] = df
    mock['dataset_name'] = 'disk_test_project'
    mock['cleaning_applied'] = False
    mock['is_automotive_data'] = True
    mock['_is_dirty'] = True

    # Save
    success, filepath = save_project_to_disk('disk_test_project')
    assert success, f"Save should succeed, got error: {filepath}"
    assert os.path.exists(filepath), f"Project file should exist at {filepath}"
    assert filepath.endswith('.aaproj'), "File should have .aaproj extension"
    assert mock.get('_is_dirty') is False, "Dirty flag should be cleared after save"

    # Clear and reload
    mock.clear()
    success = load_project_from_disk('disk_test_project')
    assert success, "Load should succeed"
    assert mock['dataset_name'] == 'disk_test_project'
    assert mock['df'].shape == (100, 9)

    # Cleanup
    delete_saved_project('disk_test_project')
    assert not os.path.exists(filepath), "Project file should be deleted"


def test_export_import_bytes():
    """Test in-memory export and import for browser download/upload."""
    mock = _setup_mock_session()

    df = _make_test_df()
    mock['df'] = df
    mock['dataset_name'] = 'export_test'
    mock['cleaning_applied'] = False

    # Export
    proj_bytes = export_project_bytes('export_test')
    assert isinstance(proj_bytes, bytes)
    assert len(proj_bytes) > 0

    # Clear and import
    mock.clear()
    success = load_project_from_bytes(proj_bytes)
    assert success
    assert mock['dataset_name'] == 'export_test'
    assert mock['df'].shape == (100, 9)


def test_list_saved_projects():
    """Test listing projects."""
    mock = _setup_mock_session()

    # Create some test projects
    for name in ['project_a', 'project_b', 'project_c']:
        df = _make_test_df()
        mock['df'] = df
        mock['dataset_name'] = name
        mock['cleaning_applied'] = False
        save_project_to_disk(name)

    projects = list_saved_projects()
    names = [p['name'] for p in projects]
    assert 'project_a' in names, "project_a should be listed"
    assert 'project_b' in names, "project_b should be listed"
    assert 'project_c' in names, "project_c should be listed"

    # Each project should have metadata
    for proj in projects:
        assert 'saved_at' in proj
        assert 'rows' in proj
        assert 'file_size_kb' in proj

    # Cleanup
    for name in ['project_a', 'project_b', 'project_c']:
        delete_saved_project(name)


def test_auto_save_and_last_session():
    """Test auto-save snapshot and retrieval."""
    mock = _setup_mock_session()

    df = _make_test_df()
    mock['df'] = df
    mock['dataset_name'] = 'autosave_test'
    mock['cleaning_applied'] = True
    mock['is_automotive_data'] = True

    # Auto-save
    auto_save_snapshot()
    assert os.path.exists(AUTOSAVE_FILE), "Auto-save file should exist"

    # Get last session metadata
    last = get_last_saved_session()
    assert last is not None, "Should find last session"
    assert last['dataset_name'] == 'autosave_test'
    assert last['rows'] == 100
    assert last['cleaning_applied'] is True

    # Cleanup
    if os.path.exists(AUTOSAVE_FILE):
        os.remove(AUTOSAVE_FILE)


def test_dirty_flag_tracking():
    """Test dirty flag management."""
    mock = _setup_mock_session()
    mock['_is_dirty'] = False

    assert not is_dirty(), "Should start clean"

    track_change()
    assert is_dirty(), "Should be dirty after track_change"
    assert '_last_change_time' in mock, "Should track change time"

    clear_dirty()
    assert not is_dirty(), "Should be clean after clear_dirty"


def test_corrupted_project_resilience():
    """Test that corrupted project files are handled gracefully."""
    mock = _setup_mock_session()

    # Case 1: Completely invalid bytes
    success = load_project_from_bytes(b"this is not a valid zip file")
    assert not success, "Should fail on invalid bytes"

    # Case 2: Valid ZIP but missing df.feather
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("config.json", '{"dataset_name": "test"}')
        zf.writestr("meta.json", '{"version": "1.0"}')
    success = load_project_from_bytes(buf.getvalue())
    assert not success, "Should fail when df.feather is missing"


def test_delete_nonexistent_project():
    """Test deleting a project that doesn't exist."""
    result = delete_saved_project('nonexistent_project_xyz')
    assert not result, "Should return False for non-existent project"


# ═══════════════════════════════════════════════════════
# RUNNER
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  [TEST] Session Persistence Test Suite")
    print("=" * 60 + "\n")

    tests = [
        ("Feather round-trip", test_feather_round_trip),
        ("Feather type preservation", test_feather_type_preservation),
        ("JSON-safe conversion", test_json_safe_conversion),
        ("Project name sanitization", test_sanitize_project_name),
        ("Full session package/restore", test_full_session_package_restore),
        ("Save/load from disk", test_save_and_load_from_disk),
        ("Export/import bytes", test_export_import_bytes),
        ("List saved projects", test_list_saved_projects),
        ("Auto-save & last session", test_auto_save_and_last_session),
        ("Dirty flag tracking", test_dirty_flag_tracking),
        ("Corrupted project resilience", test_corrupted_project_resilience),
        ("Delete nonexistent project", test_delete_nonexistent_project),
    ]

    for name, fn in tests:
        run_test(name, fn)

    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed, {failed} failed out of {passed + failed}")
    if errors:
        print(f"\n  Failures:")
        for name, err in errors:
            print(f"    FAIL {name}: {err}")
    print("=" * 60 + "\n")

    sys.exit(0 if failed == 0 else 1)
