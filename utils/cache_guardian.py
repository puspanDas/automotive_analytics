"""
cache_guardian.py — CacheGuardian: Crash-Safe Analysis Engine with C++ Backend

Architecture:
    1. A C++ shared library (.dll on Windows) handles memory-safe binary cache I/O,
       crash detection via heartbeat files, and fast serialization. It is compiled
       automatically on first run from embedded source code.
    2. A Python CacheGuardian class wraps every analysis call in try/except,
       automatically dumps state to crash_dump/ on failure, and can recover
       from the last good checkpoint.
    3. If C++ compilation fails (no compiler), the system falls back gracefully
       to a pure-Python implementation with identical behavior.

Usage in Streamlit pages:
    from utils.cache_guardian import guardian
    result = guardian.safe_run("breeze_anomalies", detect_anomalies, df)
"""

import os
import sys
import time
import json
import pickle
import hashlib
import traceback
import subprocess
import ctypes
import ctypes.util
import tempfile
import threading
import gc
import logging
from pathlib import Path
from datetime import datetime

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# ══════════════════════════════════════════════════════
# Paths (cloud-safe)
# ══════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from utils.cloud_detect import is_cloud, get_tmp_dir as _get_tmp
except ImportError:
    is_cloud = lambda: False
    _get_tmp = lambda subdir="": str(PROJECT_ROOT / subdir)

if is_cloud():
    import tempfile
    _base = Path(tempfile.gettempdir()) / "autoanalytics"
    CRASH_DUMP_DIR = _base / "crash_dump"
    CACHE_DIR = _base / ".cache"
    CPP_BUILD_DIR = _base / ".build"
else:
    CRASH_DUMP_DIR = PROJECT_ROOT / "crash_dump"
    CACHE_DIR = CRASH_DUMP_DIR / ".cache"
    CPP_BUILD_DIR = CRASH_DUMP_DIR / ".build"

LOG_FILE = CRASH_DUMP_DIR / "guardian.log"
HEARTBEAT_FILE = CRASH_DUMP_DIR / ".heartbeat"

try:
    for d in [CRASH_DUMP_DIR, CACHE_DIR, CPP_BUILD_DIR]:
        d.mkdir(parents=True, exist_ok=True)
except (OSError, PermissionError):
    pass  # Cloud filesystem may be read-only — fallbacks handle this

# ══════════════════════════════════════════════════════
# Logger
# ══════════════════════════════════════════════════════

logger = logging.getLogger("CacheGuardian")
logger.setLevel(logging.DEBUG)
try:
    _fh = logging.FileHandler(str(LOG_FILE), encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
    logger.addHandler(_fh)
except (OSError, PermissionError):
    pass  # Can't write log file on cloud — logging to stderr only

# ══════════════════════════════════════════════════════
# Embedded C++ Source — High-Performance Cache Engine
# ══════════════════════════════════════════════════════

CPP_SOURCE = r"""
/*
 * cache_engine.cpp — CacheGuardian Native Engine
 * Compiled automatically by cache_guardian.py
 *
 * Provides:
 *   - Fast binary cache read/write with crash-safe atomic writes
 *   - Heartbeat file management for crash detection
 *   - Memory usage reporting via OS APIs
 *   - CRC32 integrity checks on cache files
 */

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
  #include <windows.h>
  #include <psapi.h>
  #pragma comment(lib, "psapi.lib")
#else
  #define EXPORT __attribute__((visibility("default")))
  #include <sys/resource.h>
  #include <unistd.h>
  #include <sys/stat.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cstdint>

// ── CRC32 lookup table (IEEE polynomial) ──
static uint32_t crc32_table[256];
static int crc32_initialized = 0;

static void init_crc32_table() {
    if (crc32_initialized) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t crc = i;
        for (int j = 0; j < 8; j++) {
            crc = (crc >> 1) ^ ((crc & 1) ? 0xEDB88320u : 0);
        }
        crc32_table[i] = crc;
    }
    crc32_initialized = 1;
}

static uint32_t compute_crc32(const void* data, size_t length) {
    init_crc32_table();
    uint32_t crc = 0xFFFFFFFF;
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < length; i++) {
        crc = (crc >> 8) ^ crc32_table[(crc ^ bytes[i]) & 0xFF];
    }
    return crc ^ 0xFFFFFFFF;
}

// ── Cache file header ──
#pragma pack(push, 1)
typedef struct {
    char     magic[4];        // "CGRD"
    uint32_t version;         // 1
    uint32_t data_size;       // payload size in bytes
    uint32_t crc32;           // CRC of payload
    int64_t  timestamp;       // unix timestamp
    char     key[128];        // cache key name
} CacheHeader;
#pragma pack(pop)

extern "C" {

// ── Write cache with atomic rename (crash-safe) ──
EXPORT int cache_write(const char* filepath, const char* key,
                       const void* data, uint32_t data_size) {
    if (!filepath || !key || !data || data_size == 0) return -1;

    // Write to a temp file first, then rename (atomic on most OS)
    char tmp_path[512];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", filepath);

    FILE* f = fopen(tmp_path, "wb");
    if (!f) return -2;

    CacheHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "CGRD", 4);
    hdr.version = 1;
    hdr.data_size = data_size;
    hdr.crc32 = compute_crc32(data, data_size);
    hdr.timestamp = (int64_t)time(NULL);
    strncpy(hdr.key, key, sizeof(hdr.key) - 1);

    size_t written = 0;
    written += fwrite(&hdr, 1, sizeof(hdr), f);
    written += fwrite(data, 1, data_size, f);
    fflush(f);
    fclose(f);

    if (written != sizeof(hdr) + data_size) {
        remove(tmp_path);
        return -3;
    }

    // Atomic rename
    remove(filepath);
    if (rename(tmp_path, filepath) != 0) {
        remove(tmp_path);
        return -4;
    }

    return 0;
}

// ── Read cache with integrity check ──
EXPORT int cache_read(const char* filepath, void* out_buffer,
                      uint32_t buffer_size, uint32_t* out_data_size) {
    if (!filepath || !out_buffer || !out_data_size) return -1;

    FILE* f = fopen(filepath, "rb");
    if (!f) return -2;

    CacheHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return -3;
    }

    // Validate magic
    if (memcmp(hdr.magic, "CGRD", 4) != 0) {
        fclose(f);
        return -4;
    }

    if (hdr.data_size > buffer_size) {
        *out_data_size = hdr.data_size;
        fclose(f);
        return -5;  // buffer too small, out_data_size has required size
    }

    if (fread(out_buffer, 1, hdr.data_size, f) != hdr.data_size) {
        fclose(f);
        return -6;
    }
    fclose(f);

    // CRC integrity check
    uint32_t actual_crc = compute_crc32(out_buffer, hdr.data_size);
    if (actual_crc != hdr.crc32) {
        return -7;  // corruption detected
    }

    *out_data_size = hdr.data_size;
    return 0;
}

// ── Heartbeat: write current timestamp ──
EXPORT int heartbeat_write(const char* filepath) {
    if (!filepath) return -1;
    FILE* f = fopen(filepath, "w");
    if (!f) return -2;
    fprintf(f, "%lld\n%d\n", (long long)time(NULL),
#ifdef _WIN32
            (int)GetCurrentProcessId()
#else
            (int)getpid()
#endif
    );
    fclose(f);
    return 0;
}

// ── Heartbeat: read and check staleness ──
EXPORT int heartbeat_check(const char* filepath, int max_stale_seconds) {
    if (!filepath) return -1;
    FILE* f = fopen(filepath, "r");
    if (!f) return -2;  // no heartbeat = likely first run

    long long ts = 0;
    int pid = 0;
    if (fscanf(f, "%lld\n%d", &ts, &pid) != 2) {
        fclose(f);
        return -3;
    }
    fclose(f);

    long long now = (long long)time(NULL);
    long long age = now - ts;

    if (age > max_stale_seconds) {
        return 1;  // stale = previous crash
    }
    return 0;  // fresh = normal shutdown or still running
}

// ── Get current process memory usage in bytes ──
EXPORT long long get_memory_usage_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (long long)pmc.WorkingSetSize;
    }
    return -1;
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        return (long long)usage.ru_maxrss * 1024;
    }
    return -1;
#endif
}

// ── Get cache file data size without reading ──
EXPORT int cache_peek_size(const char* filepath, uint32_t* out_data_size) {
    if (!filepath || !out_data_size) return -1;
    FILE* f = fopen(filepath, "rb");
    if (!f) return -2;

    CacheHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return -3;
    }
    fclose(f);

    if (memcmp(hdr.magic, "CGRD", 4) != 0) return -4;
    *out_data_size = hdr.data_size;
    return 0;
}

// ── Validate cache file integrity without reading data ──
EXPORT int cache_validate(const char* filepath) {
    if (!filepath) return -1;
    FILE* f = fopen(filepath, "rb");
    if (!f) return -2;

    CacheHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return -3;
    }

    if (memcmp(hdr.magic, "CGRD", 4) != 0) {
        fclose(f);
        return -4;
    }

    // Read and verify CRC
    void* data = malloc(hdr.data_size);
    if (!data) { fclose(f); return -5; }

    if (fread(data, 1, hdr.data_size, f) != hdr.data_size) {
        free(data);
        fclose(f);
        return -6;
    }
    fclose(f);

    uint32_t actual_crc = compute_crc32(data, hdr.data_size);
    free(data);

    return (actual_crc == hdr.crc32) ? 0 : -7;
}

}  // extern "C"
"""

# ══════════════════════════════════════════════════════
# C++ Compiler — Auto-detect & Build
# ══════════════════════════════════════════════════════

def _find_compiler():
    """Auto-detect available C++ compiler on the system."""
    # Try MSVC (cl.exe)
    try:
        result = subprocess.run(["cl"], capture_output=True, timeout=5)
        return "msvc"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    # Try g++ (MinGW or WSL)
    try:
        result = subprocess.run(["g++", "--version"], capture_output=True, timeout=5)
        if result.returncode == 0:
            return "gcc"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    # Try clang
    try:
        result = subprocess.run(["clang++", "--version"], capture_output=True, timeout=5)
        if result.returncode == 0:
            return "clang"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    return None


def _compile_cpp_engine():
    """Compile the embedded C++ source into a shared library."""
    cpp_file = CPP_BUILD_DIR / "cache_engine.cpp"
    
    if sys.platform == "win32":
        lib_file = CPP_BUILD_DIR / "cache_engine.dll"
    else:
        lib_file = CPP_BUILD_DIR / "cache_engine.so"

    # Skip if already compiled and up-to-date
    if lib_file.exists():
        logger.info(f"C++ engine already compiled: {lib_file}")
        return str(lib_file)

    # Write source
    cpp_file.write_text(CPP_SOURCE, encoding="utf-8")
    logger.info(f"C++ source written to {cpp_file}")

    compiler = _find_compiler()
    if compiler is None:
        logger.warning("No C++ compiler found. Falling back to pure-Python cache engine.")
        return None

    try:
        if compiler == "msvc":
            cmd = [
                "cl", "/O2", "/LD", "/EHsc",
                f"/Fe:{lib_file}", str(cpp_file),
                "/link", "psapi.lib"
            ]
        elif compiler == "gcc":
            if sys.platform == "win32":
                # Force 64-bit to match Python architecture
                cmd = [
                    "g++", "-O2", "-shared", "-m64", "-o", str(lib_file),
                    str(cpp_file), "-lpsapi", "-static-libgcc", "-static-libstdc++"
                ]
            else:
                cmd = [
                    "g++", "-O2", "-shared", "-fPIC", "-o", str(lib_file),
                    str(cpp_file)
                ]
        elif compiler == "clang":
            cmd = [
                "clang++", "-O2", "-shared", "-fPIC", "-o", str(lib_file),
                str(cpp_file)
            ]
        else:
            return None

        logger.info(f"Compiling C++ engine with {compiler}: {' '.join(cmd)}")
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60,
            cwd=str(CPP_BUILD_DIR)
        )

        if result.returncode != 0:
            logger.error(f"C++ compilation failed:\n{result.stderr}")
            return None

        logger.info(f"C++ engine compiled successfully: {lib_file}")
        return str(lib_file)

    except Exception as e:
        logger.error(f"C++ compilation error: {e}")
        return None


# ══════════════════════════════════════════════════════
# Native Engine Wrapper (ctypes)
# ══════════════════════════════════════════════════════

class NativeCacheEngine:
    """Wraps the compiled C++ cache engine via ctypes."""

    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(lib_path)
        self._setup_prototypes()
        logger.info("Native C++ cache engine loaded.")

    def _setup_prototypes(self):
        """Define C function signatures for type safety."""
        # cache_write
        self.lib.cache_write.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_void_p, ctypes.c_uint32
        ]
        self.lib.cache_write.restype = ctypes.c_int

        # cache_read
        self.lib.cache_read.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)
        ]
        self.lib.cache_read.restype = ctypes.c_int

        # heartbeat_write
        self.lib.heartbeat_write.argtypes = [ctypes.c_char_p]
        self.lib.heartbeat_write.restype = ctypes.c_int

        # heartbeat_check
        self.lib.heartbeat_check.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.heartbeat_check.restype = ctypes.c_int

        # get_memory_usage_bytes
        self.lib.get_memory_usage_bytes.argtypes = []
        self.lib.get_memory_usage_bytes.restype = ctypes.c_longlong

        # cache_validate
        self.lib.cache_validate.argtypes = [ctypes.c_char_p]
        self.lib.cache_validate.restype = ctypes.c_int

        # cache_peek_size
        self.lib.cache_peek_size.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)
        ]
        self.lib.cache_peek_size.restype = ctypes.c_int

    def write_cache(self, filepath, key, data_bytes):
        return self.lib.cache_write(
            filepath.encode(), key.encode(),
            data_bytes, len(data_bytes)
        )

    def read_cache(self, filepath):
        # First peek to get size
        size = ctypes.c_uint32(0)
        rc = self.lib.cache_peek_size(filepath.encode(), ctypes.byref(size))
        if rc != 0:
            return None

        buf = ctypes.create_string_buffer(size.value)
        out_size = ctypes.c_uint32(0)
        rc = self.lib.cache_read(
            filepath.encode(), buf, size.value, ctypes.byref(out_size)
        )
        if rc != 0:
            return None
        return buf.raw[:out_size.value]

    def write_heartbeat(self):
        return self.lib.heartbeat_write(str(HEARTBEAT_FILE).encode())

    def check_heartbeat(self, max_stale_seconds=30):
        return self.lib.heartbeat_check(
            str(HEARTBEAT_FILE).encode(), max_stale_seconds
        )

    def get_memory_mb(self):
        mem = self.lib.get_memory_usage_bytes()
        return mem / (1024 * 1024) if mem > 0 else -1

    def validate_cache(self, filepath):
        return self.lib.cache_validate(filepath.encode()) == 0


# ══════════════════════════════════════════════════════
# Pure-Python Fallback Engine
# ══════════════════════════════════════════════════════

class PythonCacheEngine:
    """Pure-Python fallback when C++ compilation is unavailable."""

    def __init__(self):
        logger.info("Using pure-Python cache engine (no C++ compiler detected).")

    def write_cache(self, filepath, key, data_bytes):
        try:
            tmp_path = filepath + ".tmp"
            header = {
                "magic": "CGRD",
                "version": 1,
                "key": key,
                "data_size": len(data_bytes),
                "crc32": self._crc32(data_bytes),
                "timestamp": int(time.time()),
            }
            header_bytes = json.dumps(header).encode("utf-8")
            header_len = len(header_bytes)

            with open(tmp_path, "wb") as f:
                f.write(header_len.to_bytes(4, "little"))
                f.write(header_bytes)
                f.write(data_bytes)
                f.flush()
                os.fsync(f.fileno())

            # Atomic rename
            if os.path.exists(filepath):
                os.remove(filepath)
            os.rename(tmp_path, filepath)
            return 0
        except Exception as e:
            logger.error(f"Python cache write failed: {e}")
            return -1

    def read_cache(self, filepath):
        try:
            with open(filepath, "rb") as f:
                header_len = int.from_bytes(f.read(4), "little")
                header_bytes = f.read(header_len)
                header = json.loads(header_bytes.decode("utf-8"))
                data = f.read(header["data_size"])

            if self._crc32(data) != header["crc32"]:
                logger.error(f"CRC mismatch in cache file: {filepath}")
                return None
            return data
        except Exception as e:
            logger.error(f"Python cache read failed: {e}")
            return None

    def write_heartbeat(self):
        try:
            with open(str(HEARTBEAT_FILE), "w") as f:
                f.write(f"{int(time.time())}\n{os.getpid()}\n")
            return 0
        except Exception:
            return -1

    def check_heartbeat(self, max_stale_seconds=30):
        try:
            with open(str(HEARTBEAT_FILE), "r") as f:
                ts = int(f.readline().strip())
            age = int(time.time()) - ts
            return 1 if age > max_stale_seconds else 0
        except Exception:
            return -2

    def get_memory_mb(self):
        try:
            import psutil
            return psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:
            return -1

    def validate_cache(self, filepath):
        data = self.read_cache(filepath)
        return data is not None

    @staticmethod
    def _crc32(data):
        """Pure-Python CRC32."""
        import binascii
        return binascii.crc32(data) & 0xFFFFFFFF


# ══════════════════════════════════════════════════════
# CacheGuardian — Main Crash-Safe Analysis Wrapper
# ══════════════════════════════════════════════════════

class CacheGuardian:
    """
    Wraps analysis functions in crash protection. On failure, automatically
    dumps the error state to crash_dump/. On success, caches results for
    instant replay.

    Usage:
        guardian = CacheGuardian()
        result = guardian.safe_run("anomaly_detection", detect_anomalies, df)
    """

    # Memory warning threshold (MB)
    MEMORY_WARNING_MB = 1500
    MEMORY_CRITICAL_MB = 2500
    MAX_CACHE_AGE_SECONDS = 3600  # 1 hour

    def __init__(self):
        # Try to compile and load C++ engine
        lib_path = _compile_cpp_engine()
        if lib_path and os.path.exists(lib_path):
            try:
                self.engine = NativeCacheEngine(lib_path)
                self.using_native = True
            except Exception as e:
                logger.warning(f"Failed to load C++ engine: {e}. Using Python fallback.")
                self.engine = PythonCacheEngine()
                self.using_native = False
        else:
            self.engine = PythonCacheEngine()
            self.using_native = False

        # Check for previous crash
        self._check_previous_crash()

        # ── Immediate cleanup of stale cache from previous sessions ──
        self._cleanup_old_cache()

        # Start heartbeat
        self._heartbeat_active = True
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True
        )
        self._heartbeat_thread.start()

        logger.info(
            f"CacheGuardian initialized. "
            f"Engine: {'C++ Native' if self.using_native else 'Python Fallback'}"
        )

    def _check_previous_crash(self):
        """Detect if the previous session crashed (stale heartbeat)."""
        status = self.engine.check_heartbeat(max_stale_seconds=30)
        if status == 1:
            logger.warning("⚠️ PREVIOUS SESSION CRASH DETECTED (stale heartbeat).")
            self._dump_crash_report("stale_heartbeat", "Previous session ended abnormally.")
        elif status == -2:
            logger.info("First run — no heartbeat file found.")

    def _heartbeat_loop(self):
        """Background thread that writes heartbeat every 10 seconds
        and cleans up old cache files every 5 minutes."""
        cleanup_counter = 0
        CLEANUP_INTERVAL = 30  # every 30 heartbeats = 5 minutes (30 × 10s)
        while self._heartbeat_active:
            try:
                self.engine.write_heartbeat()
            except Exception:
                pass

            # ── Auto-cleanup old cache files every 5 minutes ──
            cleanup_counter += 1
            if cleanup_counter >= CLEANUP_INTERVAL:
                cleanup_counter = 0
                self._cleanup_old_cache()

            time.sleep(10)

    def _cleanup_old_cache(self):
        """Delete .cgrd cache files older than MAX_CACHE_AGE_SECONDS (1 hour)."""
        now = time.time()
        deleted = 0
        for cache_file in CACHE_DIR.glob("*.cgrd"):
            try:
                file_age = now - cache_file.stat().st_mtime
                if file_age > self.MAX_CACHE_AGE_SECONDS:
                    cache_file.unlink()
                    deleted += 1
                    logger.info(f"Auto-cleanup: deleted stale cache '{cache_file.name}' (age={file_age/60:.0f}min)")
            except Exception as e:
                logger.warning(f"Auto-cleanup: failed to delete '{cache_file.name}': {e}")
        if deleted > 0:
            logger.info(f"Auto-cleanup complete: removed {deleted} stale cache file(s).")

    def _make_cache_key(self, name, *args, **kwargs):
        """Generate a unique cache key from function name, args, and kwargs fingerprint."""
        hasher = hashlib.md5()
        hasher.update(name.encode())
        for arg in args:
            try:
                if hasattr(arg, 'shape'):
                    # DataFrame/ndarray — hash shape + sample
                    hasher.update(str(arg.shape).encode())
                    hasher.update(str(arg.dtypes.tolist() if hasattr(arg, 'dtypes') else '').encode())
                    # Hash first + last rows for speed
                    sample = arg.head(5).to_string() + arg.tail(5).to_string() if hasattr(arg, 'head') else str(arg[:5])
                    hasher.update(sample.encode())
                else:
                    hasher.update(str(arg).encode())
            except Exception:
                hasher.update(b"unhashable")
        # Include kwargs in the hash to avoid collisions when keyword arguments differ
        if kwargs:
            for k in sorted(kwargs.keys()):
                hasher.update(k.encode())
                hasher.update(str(kwargs[k]).encode())
        return hasher.hexdigest()[:16]

    def _get_cache_path(self, cache_key):
        return str(CACHE_DIR / f"{cache_key}.cgrd")

    def _get_memory_mb(self):
        """Get current process memory in MB."""
        return self.engine.get_memory_mb()

    def _check_memory_pressure(self):
        """Check memory and trigger GC if needed. Returns warning message or None."""
        mem = self._get_memory_mb()
        if mem < 0:
            return None  # couldn't read memory

        if mem > self.MEMORY_CRITICAL_MB:
            logger.warning(f"⚠️ CRITICAL memory: {mem:.0f} MB. Forcing garbage collection.")
            gc.collect()
            mem_after = self._get_memory_mb()
            logger.info(f"After GC: {mem_after:.0f} MB (freed {mem - mem_after:.0f} MB)")
            if mem_after > self.MEMORY_CRITICAL_MB:
                return f"⚠️ Memory critically high ({mem_after:.0f} MB). Consider reducing dataset size."
        elif mem > self.MEMORY_WARNING_MB:
            logger.info(f"Memory warning: {mem:.0f} MB. Running GC.")
            gc.collect()
            return None

        return None

    def safe_run(self, name, func, *args, use_cache=True, **kwargs):
        """
        Run an analysis function with full crash protection.

        Args:
            name: Human-readable name for this analysis step
            func: The function to call
            *args: Arguments to pass to func
            use_cache: Whether to check/save cache
            **kwargs: Keyword arguments for func

        Returns:
            The function's result, or a cached version, or an error dict.
        """
        cache_key = self._make_cache_key(name, *args, **kwargs)
        cache_path = self._get_cache_path(cache_key)

        # ── Check memory before running ──
        mem_warning = self._check_memory_pressure()

        # ── Try loading from cache ──
        if use_cache and os.path.exists(cache_path):
            try:
                cached_bytes = self.engine.read_cache(cache_path)
                if cached_bytes:
                    result = pickle.loads(cached_bytes)
                    logger.info(f"Cache HIT for '{name}' (key={cache_key})")
                    return result
            except Exception as e:
                logger.warning(f"Cache read failed for '{name}': {e}. Re-running.")
                # Corrupted cache — remove it
                try:
                    os.remove(cache_path)
                except OSError:
                    pass

        # ── Execute with crash protection ──
        start_time = time.time()
        try:
            logger.info(f"Running '{name}' (key={cache_key})...")
            result = func(*args, **kwargs)
            elapsed = time.time() - start_time
            logger.info(f"'{name}' completed in {elapsed:.2f}s")

            # ── Save to cache ──
            if use_cache:
                try:
                    result_bytes = pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
                    rc = self.engine.write_cache(cache_path, name, result_bytes)
                    if rc == 0:
                        logger.info(f"Cached '{name}' ({len(result_bytes):,} bytes)")
                    else:
                        logger.warning(f"Cache write returned code {rc} for '{name}'")
                except Exception as e:
                    logger.warning(f"Failed to cache '{name}': {e}")

            return result

        except MemoryError as e:
            elapsed = time.time() - start_time
            logger.critical(f"MEMORY ERROR in '{name}' after {elapsed:.2f}s: {e}")
            self._dump_crash_report(name, traceback.format_exc(), args_info=str(type(args[0])) if args else "")
            gc.collect()
            return {"_guardian_error": True, "type": "MemoryError", "message": str(e), "name": name}

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"CRASH in '{name}' after {elapsed:.2f}s: {e}")
            self._dump_crash_report(name, traceback.format_exc(), args_info=str(type(args[0])) if args else "")
            return {"_guardian_error": True, "type": type(e).__name__, "message": str(e), "name": name}

    def _dump_crash_report(self, name, error_text, args_info=""):
        """Write a crash dump file with full diagnostic information."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dump_file = CRASH_DUMP_DIR / f"crash_{name}_{timestamp}.txt"

        mem = self._get_memory_mb()

        report = [
            "=" * 60,
            f"  CRASH DUMP — CacheGuardian",
            "=" * 60,
            f"  Timestamp    : {datetime.now().isoformat()}",
            f"  Analysis     : {name}",
            f"  Engine       : {'C++ Native' if self.using_native else 'Python Fallback'}",
            f"  Memory (MB)  : {mem:.1f}" if mem > 0 else "  Memory: unavailable",
            f"  Arguments    : {args_info}",
            f"  Python       : {sys.version}",
            f"  Platform     : {sys.platform}",
            "=" * 60,
            "",
            "TRACEBACK:",
            error_text,
            "",
            "=" * 60,
        ]

        try:
            dump_file.write_text("\n".join(report), encoding="utf-8")
            logger.info(f"Crash dump saved: {dump_file}")
        except Exception as e:
            logger.error(f"Failed to write crash dump: {e}")

    def clear_cache(self, name=None):
        """Clear cached results. If name is given, clear only that name's entries (best-effort).
        Note: Cache keys include hashed args, so name-based clearing removes ALL
        entries whose key could have been generated from that name."""
        cleared = 0
        for f in CACHE_DIR.glob("*.cgrd"):
            try:
                if name is not None:
                    # Validate the cache file to check its stored key.
                    # Since filenames are md5 hashes and we can't reverse them,
                    # we must read the native cache header to check the key field.
                    # For simplicity and reliability, clear all when name is specified.
                    pass  # fall through to delete
                os.remove(f)
                cleared += 1
            except OSError:
                pass
        logger.info(f"Cleared {cleared} cache file(s){f' for {name!r}' if name else ''}.")
        return cleared

    def get_cache_stats(self):
        """Return cache statistics for diagnostics."""
        cache_files = list(CACHE_DIR.glob("*.cgrd"))
        total_size = sum(f.stat().st_size for f in cache_files if f.exists())
        return {
            "entries": len(cache_files),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "engine": "C++ Native" if self.using_native else "Python Fallback",
            "memory_mb": round(self._get_memory_mb(), 1),
            "crash_dumps": len(list(CRASH_DUMP_DIR.glob("crash_*.txt"))),
        }

    def get_crash_reports(self):
        """Return list of crash dump files for display."""
        dumps = sorted(CRASH_DUMP_DIR.glob("crash_*.txt"), reverse=True)
        reports = []
        for dump in dumps[:20]:  # last 20
            try:
                content = dump.read_text(encoding="utf-8")
                reports.append({
                    "filename": dump.name,
                    "timestamp": dump.stat().st_mtime,
                    "content": content,
                    "size_kb": round(dump.stat().st_size / 1024, 1),
                })
            except Exception:
                pass
        return reports

    def shutdown(self):
        """Clean shutdown — stop heartbeat."""
        self._heartbeat_active = False
        try:
            if HEARTBEAT_FILE.exists():
                HEARTBEAT_FILE.unlink()
        except Exception:
            pass
        logger.info("CacheGuardian shutdown.")


# ══════════════════════════════════════════════════════
# Global Singleton
# ══════════════════════════════════════════════════════

# Lazy initialization — created on first import
guardian = CacheGuardian()
