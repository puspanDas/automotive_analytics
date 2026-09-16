"""
💾 Session Manager — Project Save, Reopen & Exit Confirmation Engine

Provides full session persistence to local disk:
- Save / Load projects as .aaproj files (ZIP of Feather + JSON)
- Auto-save emergency snapshots
- Dirty-flag tracking for unsaved changes
- Listing, deleting, and resuming saved projects

Cloud-safe: Uses /tmp/ on Streamlit Cloud where the project root is read-only.
"""

import os
import io
import json
import time
import zipfile
import hashlib
import logging
from datetime import datetime
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

try:
    from utils.cloud_detect import is_cloud, get_tmp_dir
except ImportError:
    is_cloud = lambda: False
    get_tmp_dir = lambda subdir="": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), subdir)

logger = logging.getLogger("SessionManager")

# ── Paths (cloud-aware) ────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get_saved_projects_dir():
    if is_cloud():
        return get_tmp_dir("saved_projects")
    return os.path.join(PROJECT_ROOT, "saved_projects")


def _get_cache_dir():
    if is_cloud():
        return get_tmp_dir(".cache")
    return os.path.join(PROJECT_ROOT, ".cache")


def _get_autosave_file():
    return os.path.join(_get_cache_dir(), "last_session.aaproj")


# Legacy module-level constants (for backward compatibility with app.py imports)
SAVED_PROJECTS_DIR = os.path.join(PROJECT_ROOT, "saved_projects")
CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache")
AUTOSAVE_FILE = os.path.join(CACHE_DIR, "last_session.aaproj")


def is_cloud_env() -> bool:
    """Public helper for UI code to check if we're running on cloud."""
    return is_cloud()

# Session state keys that hold serialisable config / metadata
_CONFIG_KEYS = [
    "dataset_name",
    "cleaning_applied",
    "is_automotive_data",
    "chunk_mode",
    "chunk_metadata",
    "custom_mapping",
    "chart_configs",
    "ml_results",
    "breeze_results",
    "chat_history",
    "_sentinel_nodes",
    "_sentinel_edges",
]

# Session state keys that hold DataFrames
_DF_KEYS = ["df", "original_df"]


def _ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def _sanitize_project_name(name: str) -> str:
    """Sanitize a project name for use as a filename."""
    safe = "".join(c if c.isalnum() or c in (' ', '-', '_', '.') else '_' for c in name)
    return safe.strip() or "untitled_project"


def _df_to_feather_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to Feather (Arrow IPC) bytes with LZ4 compression."""
    # Ensure column names are strings (Arrow requires it)
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    feather.write_feather(table, buf, compression='lz4')
    return buf.getvalue()


def _feather_bytes_to_df(data: bytes) -> pd.DataFrame:
    """Deserialize Feather bytes back to a DataFrame."""
    buf = io.BytesIO(data)
    return feather.read_table(buf).to_pandas()


def _make_json_safe(obj):
    """Recursively convert non-JSON-serializable types for storage."""
    import numpy as np

    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(item) for item in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        # Skip DataFrames in config (they're handled separately)
        return None
    # Fallback: try str
    try:
        return str(obj)
    except Exception:
        return None


# ═══════════════════════════════════════════════════════
# DIRTY-FLAG TRACKING
# ═══════════════════════════════════════════════════════

def track_change():
    """Mark the current session as having unsaved changes."""
    import streamlit as st
    st.session_state._is_dirty = True
    st.session_state._last_change_time = time.time()


def is_dirty() -> bool:
    """Check whether there are unsaved changes in the session."""
    import streamlit as st
    return st.session_state.get('_is_dirty', False)


def clear_dirty():
    """Clear the dirty flag after a successful save."""
    import streamlit as st
    st.session_state._is_dirty = False


# ═══════════════════════════════════════════════════════
# PACKAGING — Session State → .aaproj ZIP
# ═══════════════════════════════════════════════════════

def _package_session_state() -> bytes:
    """
    Package the current Streamlit session state into a .aaproj ZIP archive.
    Contains:
      - df.feather          — active DataFrame
      - original_df.feather — original (pre-cleaning) DataFrame
      - config.json         — all serialisable session configs
      - meta.json           — project metadata (timestamp, version, etc.)

    Raises RuntimeError if the primary DataFrame ('df') cannot be serialized.
    """
    import streamlit as st

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        # ── DataFrames ──
        for key in _DF_KEYS:
            df = st.session_state.get(key)
            if df is not None and isinstance(df, pd.DataFrame):
                try:
                    feather_data = _df_to_feather_bytes(df)
                    zf.writestr(f"{key}.feather", feather_data)
                except Exception as e:
                    if key == "df":
                        # Primary DataFrame MUST serialize — fail loudly
                        raise RuntimeError(
                            f"Failed to serialize active DataFrame: {e}"
                        ) from e
                    # Secondary DataFrames (e.g. original_df) — warn & skip
                    logger.warning(f"Failed to serialize {key}: {e}")

        # ── Configs ──
        config = {}
        for key in _CONFIG_KEYS:
            val = st.session_state.get(key)
            if val is not None:
                config[key] = _make_json_safe(val)

        zf.writestr("config.json", json.dumps(config, indent=2, default=str))

        # ── Metadata ──
        df = st.session_state.get('df')
        meta = {
            "version": "1.0",
            "saved_at": datetime.now().isoformat(),
            "dataset_name": st.session_state.get('dataset_name', 'Unknown'),
            "rows": len(df) if df is not None else 0,
            "columns": len(df.columns) if df is not None else 0,
            "cleaning_applied": st.session_state.get('cleaning_applied', False),
            "is_automotive": st.session_state.get('is_automotive_data', False),
            "chunk_mode": st.session_state.get('chunk_mode', False),
        }
        zf.writestr("meta.json", json.dumps(meta, indent=2))

    return buf.getvalue()


def _restore_session_state(archive_bytes: bytes) -> bool:
    """
    Restore session state from a .aaproj ZIP archive.
    Returns True on success, False on failure.
    """
    import streamlit as st

    try:
        buf = io.BytesIO(archive_bytes)
        with zipfile.ZipFile(buf, 'r') as zf:
            names = zf.namelist()

            # ── DataFrames ──
            for key in _DF_KEYS:
                fname = f"{key}.feather"
                if fname in names:
                    feather_data = zf.read(fname)
                    df = _feather_bytes_to_df(feather_data)
                    st.session_state[key] = df
                else:
                    # Only clear if it's the active df (original_df may not exist)
                    if key == "df":
                        return False  # No active data — invalid project

            # ── Configs ──
            if "config.json" in names:
                config = json.loads(zf.read("config.json"))
                for key, val in config.items():
                    st.session_state[key] = val

        # ── Post-restore housekeeping ──
        st.session_state._is_dirty = False
        st.session_state._sidebar_stats = None  # force stats refresh
        st.session_state.pending_large_file = None

        # Re-detect automotive columns
        from utils.automotive import detect_columns
        df = st.session_state.get('df')
        if df is not None:
            detected = detect_columns(df)
            st.session_state.is_automotive_data = len(detected) > 0

        logger.info("Session state restored successfully")
        return True

    except Exception as e:
        logger.error(f"Failed to restore session: {e}")
        return False


# ═══════════════════════════════════════════════════════
# SAVE / LOAD — Local Disk
# ═══════════════════════════════════════════════════════

def save_project_to_disk(project_name: str, is_autosave: bool = False) -> tuple:
    """
    Save the current session to saved_projects/<project_name>.aaproj.
    Returns a tuple (success: bool, filepath_or_error: str).
    Uses cloud-aware paths.
    """
    if is_autosave:
        cache_dir = _get_cache_dir()
        _ensure_dir(cache_dir)
        filepath = os.path.join(cache_dir, "last_session.aaproj")
    else:
        saved_dir = _get_saved_projects_dir()
        _ensure_dir(saved_dir)
        safe_name = _sanitize_project_name(project_name)
        filepath = os.path.join(saved_dir, f"{safe_name}.aaproj")

    try:
        archive = _package_session_state()
        with open(filepath, 'wb') as f:
            f.write(archive)

        if not is_autosave:
            clear_dirty()

        logger.info(f"Project saved: {filepath} ({len(archive) / 1024:.1f} KB)")
        return True, filepath

    except (OSError, PermissionError) as e:
        logger.warning(f"Disk save failed (read-only filesystem?): {e}")
        return False, f"Disk save unavailable on cloud. Use Download .aaproj instead."
    except Exception as e:
        logger.error(f"Failed to save project '{project_name}': {e}")
        return False, str(e)


def load_project_from_disk(filepath_or_name: str) -> bool:
    """
    Load a project from local disk.
    Accepts either a full path or just the project name (looks in saved_projects/).
    Returns True on success.
    """
    # Resolve path
    if os.path.isabs(filepath_or_name) or os.path.exists(filepath_or_name):
        filepath = filepath_or_name
    else:
        safe_name = _sanitize_project_name(filepath_or_name)
        saved_dir = _get_saved_projects_dir()
        filepath = os.path.join(saved_dir, f"{safe_name}.aaproj")

    if not os.path.exists(filepath):
        logger.error(f"Project file not found: {filepath}")
        return False

    try:
        with open(filepath, 'rb') as f:
            archive_bytes = f.read()
        return _restore_session_state(archive_bytes)
    except (OSError, PermissionError) as e:
        logger.warning(f"Could not read project file: {e}")
        return False


# ═══════════════════════════════════════════════════════
# EXPORT / IMPORT — In-Memory (for st.download_button)
# ═══════════════════════════════════════════════════════

def export_project_bytes(project_name: str = "project") -> Optional[bytes]:
    """
    Package the current session into .aaproj bytes for browser download.
    Returns None on failure instead of crashing.

    Uses a cached snapshot keyed on the DataFrame shape + dirty-flag
    to avoid re-serializing on every Streamlit render cycle.
    """
    import streamlit as st

    # Build a lightweight cache key from data shape + dirty timestamp
    df = st.session_state.get('df')
    cache_key = None
    if df is not None and isinstance(df, pd.DataFrame):
        cache_key = (
            df.shape,
            id(df),
            st.session_state.get('_last_change_time', 0),
        )

    # Return cached bytes if the data hasn't changed
    prev_key = st.session_state.get('_export_cache_key')
    prev_bytes = st.session_state.get('_export_cache_bytes')
    if cache_key is not None and cache_key == prev_key and prev_bytes is not None:
        return prev_bytes

    try:
        data = _package_session_state()
        # Cache the result for subsequent renders
        st.session_state._export_cache_key = cache_key
        st.session_state._export_cache_bytes = data
        return data
    except Exception as e:
        logger.error(f"Failed to export project: {e}")
        return None


def load_project_from_bytes(file_bytes: bytes) -> bool:
    """
    Restore session state from uploaded .aaproj bytes.
    """
    return _restore_session_state(file_bytes)


# ═══════════════════════════════════════════════════════
# PROJECT LISTING & MANAGEMENT
# ═══════════════════════════════════════════════════════

def list_saved_projects() -> list:
    """
    List all saved projects with metadata.
    Returns a list of dicts: {name, filepath, saved_at, rows, columns, dataset_name, file_size_kb}.
    """
    saved_dir = _get_saved_projects_dir()
    try:
        _ensure_dir(saved_dir)
    except OSError:
        return []

    projects = []

    try:
        dir_contents = os.listdir(saved_dir)
    except (OSError, PermissionError):
        return []

    for fname in dir_contents:
        if not fname.endswith('.aaproj'):
            continue

        filepath = os.path.join(saved_dir, fname)
        project_info = {
            "name": fname.replace('.aaproj', ''),
            "filepath": filepath,
            "file_size_kb": round(os.path.getsize(filepath) / 1024, 1),
        }

        # Try to extract metadata from the archive
        try:
            with zipfile.ZipFile(filepath, 'r') as zf:
                if "meta.json" in zf.namelist():
                    meta = json.loads(zf.read("meta.json"))
                    project_info.update({
                        "saved_at": meta.get("saved_at", "Unknown"),
                        "rows": meta.get("rows", 0),
                        "columns": meta.get("columns", 0),
                        "dataset_name": meta.get("dataset_name", "Unknown"),
                        "is_automotive": meta.get("is_automotive", False),
                        "cleaning_applied": meta.get("cleaning_applied", False),
                    })
                else:
                    project_info.update({
                        "saved_at": datetime.fromtimestamp(os.path.getmtime(filepath)).isoformat(),
                        "rows": 0, "columns": 0, "dataset_name": "Unknown",
                    })
        except Exception:
            project_info.update({
                "saved_at": datetime.fromtimestamp(os.path.getmtime(filepath)).isoformat(),
                "rows": 0, "columns": 0, "dataset_name": "Unknown",
            })

        projects.append(project_info)

    # Sort newest first
    projects.sort(key=lambda p: p.get("saved_at", ""), reverse=True)
    return projects


def delete_saved_project(project_name: str) -> bool:
    """Delete a saved project from disk."""
    safe_name = _sanitize_project_name(project_name)
    saved_dir = _get_saved_projects_dir()
    filepath = os.path.join(saved_dir, f"{safe_name}.aaproj")
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            logger.info(f"Project deleted: {filepath}")
            return True
    except (OSError, PermissionError):
        logger.warning(f"Could not delete project: {filepath}")
    return False


def get_last_saved_session() -> Optional[dict]:
    """
    Return metadata of the most recent auto-saved session (if any).
    Returns None if no auto-save exists.
    """
    autosave_file = _get_autosave_file()
    if not os.path.exists(autosave_file):
        return None

    try:
        with zipfile.ZipFile(autosave_file, 'r') as zf:
            if "meta.json" in zf.namelist():
                meta = json.loads(zf.read("meta.json"))
                meta["filepath"] = autosave_file
                meta["file_size_kb"] = round(os.path.getsize(autosave_file) / 1024, 1)
                return meta
    except Exception:
        pass
    return None


def auto_save_snapshot():
    """Write an emergency auto-save snapshot to .cache/last_session.aaproj."""
    try:
        success, result = save_project_to_disk("__autosave__", is_autosave=True)
        if not success:
            logger.warning(f"Auto-save failed: {result}")
    except Exception as e:
        logger.warning(f"Auto-save skipped: {e}")
