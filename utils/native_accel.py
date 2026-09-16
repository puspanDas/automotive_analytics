"""
native_accel.py — Python wrapper for the C++ data acceleration engine.

Auto-compiles utils/native/data_engine.cpp on first import using the same
compiler detection logic as cache_guardian.py. Falls back gracefully to
pure-Python/NumPy if compilation fails or no compiler is available.

Usage:
    from utils.native_accel import native_row_count, native_column_stats, native_zscore_outliers
    count = native_row_count(raw_bytes)
    stats = native_column_stats(numpy_array)
    outliers = native_zscore_outliers(numpy_array, threshold=3.0)
"""

import os
import sys
import ctypes
import subprocess
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger("NativeAccel")

# ══════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════

_THIS_DIR = Path(__file__).resolve().parent
_CPP_SOURCE = _THIS_DIR / "native" / "data_engine.cpp"
_PROJECT_ROOT = _THIS_DIR.parent
_BUILD_DIR = _PROJECT_ROOT / "crash_dump" / ".build"
_BUILD_DIR.mkdir(parents=True, exist_ok=True)

if sys.platform == "win32":
    _LIB_FILE = _BUILD_DIR / "data_engine.dll"
else:
    _LIB_FILE = _BUILD_DIR / "data_engine.so"


# ══════════════════════════════════════════════════════
# Compiler Detection (reused from cache_guardian.py)
# ══════════════════════════════════════════════════════

def _find_compiler():
    """Auto-detect a C++ compiler that can produce DLLs matching Python's bitness."""
    import struct
    py_bits = struct.calcsize('P') * 8  # 32 or 64

    # On Windows, check for 64-bit MinGW from WinGet packages first
    if sys.platform == "win32" and py_bits == 64:
        winget_dir = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.exists():
            for gpp in winget_dir.rglob("g++.exe"):
                if "mingw64" in str(gpp):
                    try:
                        r = subprocess.run([str(gpp), "-dumpmachine"], capture_output=True, text=True, timeout=5)
                        if r.returncode == 0 and "x86_64" in r.stdout:
                            return ("gcc", str(gpp))
                    except (FileNotFoundError, subprocess.TimeoutExpired):
                        pass

    # Try MSVC (cl.exe)
    try:
        subprocess.run(["cl"], capture_output=True, timeout=5)
        return ("msvc", "cl")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try g++ on PATH — check if bitness matches
    try:
        r = subprocess.run(["g++", "--version"], capture_output=True, timeout=5)
        if r.returncode == 0:
            dm = subprocess.run(["g++", "-dumpmachine"], capture_output=True, text=True, timeout=5)
            is_64 = "x86_64" in dm.stdout or "64" in dm.stdout
            if (py_bits == 64 and is_64) or (py_bits == 32 and not is_64):
                return ("gcc", "g++")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try clang
    try:
        r = subprocess.run(["clang++", "--version"], capture_output=True, timeout=5)
        if r.returncode == 0:
            return ("clang", "clang++")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return None


def _compile():
    """Compile data_engine.cpp into a shared library."""
    if _LIB_FILE.exists():
        # Check if source is newer than binary
        if _CPP_SOURCE.stat().st_mtime <= _LIB_FILE.stat().st_mtime:
            logger.info(f"C++ data engine already compiled: {_LIB_FILE}")
            return str(_LIB_FILE)

    compiler_info = _find_compiler()
    if not compiler_info:
        logger.warning("No C++ compiler found. Native acceleration unavailable.")
        return None

    compiler, compiler_path = compiler_info

    try:
        if compiler == "msvc":
            cmd = [compiler_path, "/O2", "/LD", "/EHsc", f"/Fe:{_LIB_FILE}", str(_CPP_SOURCE)]
        elif compiler == "gcc":
            flags = ["-O2", "-shared", "-o", str(_LIB_FILE), str(_CPP_SOURCE)]
            if sys.platform == "win32":
                flags.extend(["-static-libgcc", "-static-libstdc++", "-static"])
            else:
                flags.insert(2, "-fPIC")
            cmd = [compiler_path] + flags
        elif compiler == "clang":
            cmd = [compiler_path, "-O2", "-shared", "-fPIC", "-o", str(_LIB_FILE), str(_CPP_SOURCE)]
        else:
            return None

        logger.info(f"Compiling data engine with {compiler}: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=str(_BUILD_DIR))

        if result.returncode != 0:
            logger.error(f"Compilation failed:\n{result.stderr}")
            return None

        logger.info(f"C++ data engine compiled: {_LIB_FILE}")
        return str(_LIB_FILE)

    except Exception as e:
        logger.error(f"Compilation error: {e}")
        return None


# ══════════════════════════════════════════════════════
# Library Loading & ctypes Setup
# ══════════════════════════════════════════════════════

class _NativeEngine:
    """Wrapper around the compiled C++ data engine."""

    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(lib_path)
        self._setup()
        logger.info("C++ data acceleration engine loaded.")

    def _setup(self):
        L = self.lib

        # fast_csv_row_count(buf, len) -> int64
        L.fast_csv_row_count.argtypes = [ctypes.c_char_p, ctypes.c_int64]
        L.fast_csv_row_count.restype = ctypes.c_int64

        # fast_column_stats(data, n, out) -> int
        L.fast_column_stats.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.c_void_p
        ]
        L.fast_column_stats.restype = ctypes.c_int

        # fast_batch_column_stats(data, nrows, ncols, out) -> int
        L.fast_batch_column_stats.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.c_int64, ctypes.c_void_p
        ]
        L.fast_batch_column_stats.restype = ctypes.c_int

        # fast_zscore_outliers(data, n, threshold, out_mask) -> int64
        L.fast_zscore_outliers.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.c_double, ctypes.POINTER(ctypes.c_int32)
        ]
        L.fast_zscore_outliers.restype = ctypes.c_int64

        # fast_crc32(data, length) -> uint32
        L.fast_crc32.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.fast_crc32.restype = ctypes.c_uint32


# ColumnStats struct matching C++ layout
class _ColumnStats(ctypes.Structure):
    _fields_ = [
        ("mean", ctypes.c_double),
        ("std_dev", ctypes.c_double),
        ("min_val", ctypes.c_double),
        ("max_val", ctypes.c_double),
        ("valid_count", ctypes.c_int64),
    ]


# ══════════════════════════════════════════════════════
# Module-Level Init — compile + load once
# ══════════════════════════════════════════════════════

_engine = None
HAS_NATIVE = False

try:
    _lib_path = _compile()
    if _lib_path and os.path.exists(_lib_path):
        _engine = _NativeEngine(_lib_path)
        HAS_NATIVE = True
except Exception as e:
    logger.warning(f"Failed to initialize native engine: {e}")


# ══════════════════════════════════════════════════════
# Public API — with graceful fallbacks
# ══════════════════════════════════════════════════════

def native_row_count(raw_bytes):
    """Count CSV data rows (excluding header) from raw bytes.
    Returns int or None if native unavailable."""
    if not HAS_NATIVE or _engine is None:
        return None
    try:
        return _engine.lib.fast_csv_row_count(raw_bytes, len(raw_bytes))
    except Exception:
        return None


def native_column_stats(arr):
    """Compute mean/std/min/max for a 1-D numpy float64 array.
    Returns dict or None if native unavailable."""
    if not HAS_NATIVE or _engine is None:
        return None
    try:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        out = _ColumnStats()
        rc = _engine.lib.fast_column_stats(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(arr), ctypes.byref(out)
        )
        if rc < 0:
            return None
        return {
            'mean': out.mean, 'std': out.std_dev,
            'min': out.min_val, 'max': out.max_val,
            'valid_count': out.valid_count,
        }
    except Exception:
        return None


def native_batch_column_stats(df_numeric):
    """Compute stats for all columns of a numeric DataFrame.
    Returns list of dicts [{col, mean, std, min, max, cv}, ...] or None."""
    if not HAS_NATIVE or _engine is None:
        return None
    try:
        cols = df_numeric.columns.tolist()
        ncols = len(cols)
        nrows = len(df_numeric)
        if ncols == 0 or nrows == 0:
            return None

        # Convert to contiguous C-order float64 array
        arr = np.ascontiguousarray(df_numeric.values, dtype=np.float64)
        out = (_ColumnStats * ncols)()

        rc = _engine.lib.fast_batch_column_stats(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nrows, ncols, ctypes.cast(out, ctypes.c_void_p)
        )
        if rc != 0:
            return None

        stats = []
        for i, c in enumerate(cols):
            s = out[i]
            cv = (s.std_dev / abs(s.mean) * 100) if (s.mean != 0 and s.valid_count > 0) else 0
            stats.append({
                'col': c, 'mean': s.mean, 'std': s.std_dev,
                'min': s.min_val, 'max': s.max_val, 'cv': cv,
            })
        return stats
    except Exception:
        return None


def native_zscore_outliers(arr, threshold=3.0):
    """Detect z-score outliers in a 1-D numpy float64 array.
    Returns (count, mask_array) or None if native unavailable."""
    if not HAS_NATIVE or _engine is None:
        return None
    try:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        n = len(arr)
        mask = np.zeros(n, dtype=np.int32)

        count = _engine.lib.fast_zscore_outliers(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n, threshold,
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        return int(count), mask.astype(bool)
    except Exception:
        return None
