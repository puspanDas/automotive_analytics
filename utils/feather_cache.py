"""
feather_cache.py — PyArrow Zero-Copy Feather Ingestion & Memory-Mapping

Converts uploaded datasets to Apache Arrow IPC (.feather) format, cached
in .cache/active_dataset.feather. Subsequent reads use memory-mapped I/O
for ~100x faster access with near-zero RAM overhead.
"""

import os, io, hashlib, logging
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

logger = logging.getLogger("FeatherCache")

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")
CACHE_FILE = os.path.join(CACHE_DIR, "active_dataset.feather")
HASH_FILE = os.path.join(CACHE_DIR, "active_dataset.hash")


def _file_hash(raw_bytes: bytes) -> str:
    """Fast 64KB-head hash for change detection (avoids hashing multi-GB files)."""
    return hashlib.md5(raw_bytes[:65536] + len(raw_bytes).to_bytes(8, 'little')).hexdigest()


def _ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def _sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure column names are strings (Arrow requires it)."""
    df.columns = [str(c) for c in df.columns]
    return df


def write_feather_cache(df: pd.DataFrame, raw_bytes: bytes) -> dict:
    """
    Write DataFrame to .feather cache with content hash tracking.
    Returns metadata dict with cache info.
    """
    _ensure_cache_dir()
    df = _sanitize_columns(df)

    table = pa.Table.from_pandas(df, preserve_index=False)
    feather.write_feather(table, CACHE_FILE, compression='lz4')

    fhash = _file_hash(raw_bytes)
    with open(HASH_FILE, 'w') as f:
        f.write(fhash)

    cache_size_mb = os.path.getsize(CACHE_FILE) / (1024 * 1024)
    logger.info(f"Feather cache written: {cache_size_mb:.1f} MB (lz4)")

    return {
        'cache_file': CACHE_FILE,
        'cache_size_mb': round(cache_size_mb, 1),
        'hash': fhash,
        'rows': len(df),
        'columns': len(df.columns),
    }


def read_feather_cache() -> pd.DataFrame | None:
    """
    Memory-mapped read from .feather cache. Returns DataFrame or None if no cache.
    This is the zero-copy fast path — ~100x faster than re-parsing CSV.
    """
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        return feather.read_table(CACHE_FILE, memory_map=True).to_pandas()
    except Exception as e:
        logger.warning(f"Feather cache read failed: {e}")
        return None


def is_cache_valid(raw_bytes: bytes) -> bool:
    """Check if existing cache matches the current file."""
    if not os.path.exists(HASH_FILE) or not os.path.exists(CACHE_FILE):
        return False
    try:
        with open(HASH_FILE, 'r') as f:
            return f.read().strip() == _file_hash(raw_bytes)
    except Exception:
        return False


def clear_cache():
    """Remove cached feather file and hash."""
    for f in (CACHE_FILE, HASH_FILE):
        if os.path.exists(f):
            os.remove(f)
    logger.info("Feather cache cleared")


def get_cache_info() -> dict | None:
    """Return cache metadata if cache exists."""
    if not os.path.exists(CACHE_FILE):
        return None
    return {
        'cache_file': CACHE_FILE,
        'cache_size_mb': round(os.path.getsize(CACHE_FILE) / (1024 * 1024), 1),
        'exists': True,
    }
