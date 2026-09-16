/*
 * data_engine.cpp — Native Data Acceleration Engine
 * Auto-compiled by native_accel.py on first import.
 *
 * Provides high-performance functions for:
 *   - CSV row counting (byte-scan, ~30x faster than Python)
 *   - Column statistics (mean/std/min/max in one pass)
 *   - Z-score anomaly detection (vectorized)
 *   - CRC32 integrity checks
 *
 * All numeric functions operate on double* arrays passed from
 * Python via ctypes — zero-copy from NumPy .ctypes.data_as().
 */

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT __attribute__((visibility("default")))
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <cfloat>

extern "C" {

/* ═══════════════════════════════════════════════════════
 * CSV Row Counter — fast byte scan
 * Counts newlines (\n) in raw buffer. Subtracts 1 for header.
 * Handles \r\n (Windows) transparently since we only count \n.
 * ═══════════════════════════════════════════════════════ */
EXPORT int64_t fast_csv_row_count(const char* buf, int64_t len) {
    if (!buf || len <= 0) return 0;

    int64_t count = 0;

    /* Process 8 bytes at a time for throughput */
    int64_t i = 0;
    int64_t fast_end = len - 7;
    for (; i < fast_end; i += 8) {
        count += (buf[i]   == '\n') + (buf[i+1] == '\n') +
                 (buf[i+2] == '\n') + (buf[i+3] == '\n') +
                 (buf[i+4] == '\n') + (buf[i+5] == '\n') +
                 (buf[i+6] == '\n') + (buf[i+7] == '\n');
    }
    /* Remainder */
    for (; i < len; i++) {
        if (buf[i] == '\n') count++;
    }

    /* If file doesn't end with \n, last row still counts */
    if (len > 0 && buf[len - 1] != '\n') count++;

    /* Subtract 1 for header row */
    return (count > 0) ? count - 1 : 0;
}


/* ═══════════════════════════════════════════════════════
 * Column Statistics — single-pass mean/std/min/max
 * Uses Welford's online algorithm for numerically stable
 * variance computation.
 * ═══════════════════════════════════════════════════════ */
typedef struct {
    double mean;
    double std_dev;
    double min_val;
    double max_val;
    int64_t valid_count;  /* non-NaN count */
} ColumnStats;

EXPORT int fast_column_stats(const double* data, int64_t n,
                             ColumnStats* out) {
    if (!data || n <= 0 || !out) return -1;

    double mn = DBL_MAX;
    double mx = -DBL_MAX;
    double mean = 0.0;
    double m2 = 0.0;
    int64_t valid = 0;

    for (int64_t i = 0; i < n; i++) {
        double x = data[i];
        /* Skip NaN */
        if (x != x) continue;

        valid++;
        double delta = x - mean;
        mean += delta / valid;
        double delta2 = x - mean;
        m2 += delta * delta2;

        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }

    out->valid_count = valid;
    if (valid == 0) {
        out->mean = 0.0;
        out->std_dev = 0.0;
        out->min_val = 0.0;
        out->max_val = 0.0;
        return 1;  /* all NaN */
    }

    out->mean = mean;
    out->std_dev = (valid > 1) ? sqrt(m2 / (valid - 1)) : 0.0;
    out->min_val = mn;
    out->max_val = mx;
    return 0;
}


/* ═══════════════════════════════════════════════════════
 * Batch Column Statistics — process multiple columns
 * data is a flat row-major array: data[row * ncols + col]
 * out must point to an array of ncols ColumnStats structs
 * ═══════════════════════════════════════════════════════ */
EXPORT int fast_batch_column_stats(const double* data, int64_t nrows,
                                   int64_t ncols, ColumnStats* out) {
    if (!data || nrows <= 0 || ncols <= 0 || !out) return -1;

    // Initialize the out array
    for (int64_t c = 0; c < ncols; c++) {
        out[c].mean = 0.0;
        out[c].std_dev = 0.0; // Temporarily used to store m2 (sum of squared diffs)
        out[c].min_val = DBL_MAX;
        out[c].max_val = -DBL_MAX;
        out[c].valid_count = 0;
    }

    // Cache-friendly sequential memory access (row-major)
    for (int64_t r = 0; r < nrows; r++) {
        for (int64_t c = 0; c < ncols; c++) {
            double x = data[r * ncols + c];
            if (x != x) continue;  /* skip NaN */

            out[c].valid_count++;
            double delta = x - out[c].mean;
            out[c].mean += delta / out[c].valid_count;
            double delta2 = x - out[c].mean;
            out[c].std_dev += delta * delta2;

            if (x < out[c].min_val) out[c].min_val = x;
            if (x > out[c].max_val) out[c].max_val = x;
        }
    }

    // Finalize std_dev computation
    for (int64_t c = 0; c < ncols; c++) {
        if (out[c].valid_count == 0) {
            out[c].mean = out[c].std_dev = out[c].min_val = out[c].max_val = 0.0;
        } else {
            double m2 = out[c].std_dev;
            out[c].std_dev = (out[c].valid_count > 1) ? sqrt(m2 / (out[c].valid_count - 1)) : 0.0;
        }
    }
    return 0;
}


/* ═══════════════════════════════════════════════════════
 * Z-Score Anomaly Detection — single column
 * Returns count of values where |z| > threshold.
 * Optionally fills out_mask (0/1 per element) if non-NULL.
 * ═══════════════════════════════════════════════════════ */
EXPORT int64_t fast_zscore_outliers(const double* data, int64_t n,
                                    double threshold, int32_t* out_mask) {
    if (!data || n <= 0) return 0;

    /* First pass: compute mean + std (Welford) */
    double mean = 0.0, m2 = 0.0;
    int64_t valid = 0;

    for (int64_t i = 0; i < n; i++) {
        double x = data[i];
        if (x != x) continue;
        valid++;
        double delta = x - mean;
        mean += delta / valid;
        m2 += delta * (x - mean);
    }

    if (valid < 2) {
        if (out_mask) memset(out_mask, 0, n * sizeof(int32_t));
        return 0;
    }

    double std_dev = sqrt(m2 / (valid - 1));
    if (std_dev < 1e-15) {
        if (out_mask) memset(out_mask, 0, n * sizeof(int32_t));
        return 0;
    }

    /* Second pass: flag outliers */
    int64_t count = 0;
    for (int64_t i = 0; i < n; i++) {
        double x = data[i];
        int is_outlier = 0;
        if (x == x) {  /* not NaN */
            double z = fabs((x - mean) / std_dev);
            if (z > threshold) is_outlier = 1;
        }
        if (out_mask) out_mask[i] = is_outlier;
        count += is_outlier;
    }

    return count;
}


/* ═══════════════════════════════════════════════════════
 * CRC32 — IEEE polynomial (shared utility)
 * ═══════════════════════════════════════════════════════ */
struct Crc32Table {
    uint32_t table[256];
    Crc32Table() {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int j = 0; j < 8; j++)
                c = (c >> 1) ^ ((c & 1) ? 0xEDB88320u : 0);
            table[i] = c;
        }
    }
};

EXPORT uint32_t fast_crc32(const void* data, uint32_t length) {
    // C++11 guarantees thread-safe initialization of static local variables
    static Crc32Table crc_table;
    
    uint32_t crc = 0xFFFFFFFF;
    const uint8_t* p = (const uint8_t*)data;
    for (uint32_t i = 0; i < length; i++)
        crc = (crc >> 8) ^ crc_table.table[(crc ^ p[i]) & 0xFF];
    return crc ^ 0xFFFFFFFF;
}

}  /* extern "C" */
