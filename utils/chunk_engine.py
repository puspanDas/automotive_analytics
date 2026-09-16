"""
chunk_engine.py — Lightweight Chunk Processing Engine for Large Datasets

Enables analysis of datasets up to 4GB on a 16GB RAM machine by reading
large CSV files in chunks and producing a smart representative sample.

All functions return standard pd.DataFrames with numpy dtypes — fully
compatible with every analytics page without any modifications.
"""

import pandas as pd
import numpy as np
import io
import logging

try:
    from utils.native_accel import native_row_count, HAS_NATIVE
except ImportError:
    native_row_count = lambda x: None
    HAS_NATIVE = False

logger = logging.getLogger("ChunkEngine")


# ══════════════════════════════════════════════════════
# Size Detection
# ══════════════════════════════════════════════════════

def get_file_size_mb(raw_bytes):
    """Return file size in MB from raw bytes."""
    return len(raw_bytes) / (1024 * 1024)


def is_large_file(raw_bytes, threshold_mb=500):
    """Return True if the file exceeds the threshold (default 500 MB)."""
    return get_file_size_mb(raw_bytes) >= threshold_mb


def estimate_memory_mb(raw_bytes):
    """
    Estimate how much RAM the full DataFrame would consume.
    Rule of thumb: Pandas uses ~2.5x the CSV file size in memory
    (due to indexes, object overhead, type widening, etc.)
    """
    file_mb = get_file_size_mb(raw_bytes)
    return round(file_mb * 2.5, 1)


# ══════════════════════════════════════════════════════
# Chunked Loading — Smart Representative Sample
# ══════════════════════════════════════════════════════

def load_csv_chunked(raw_bytes, sample_size=200_000, encoding='utf-8'):
    """
    Read a large CSV in chunks and return a smart representative sample.

    Strategy:
        1. First pass: count total rows (fast scan, no parsing)
        2. Second pass: read in chunks, collect head + random middle + tail
        3. Combine into a single DataFrame of ~sample_size rows

    Args:
        raw_bytes: Raw file bytes
        sample_size: Target number of rows in the output (default 200,000)
        encoding: File encoding (default utf-8)

    Returns:
        tuple: (df, metadata_dict)
            - df: pd.DataFrame with the sampled data
            - metadata: dict with total_rows, sample_rows, columns, strategy, file_size_mb
    """
    file_size_mb = get_file_size_mb(raw_bytes)

    # ── Step 1: Row count estimation ──
    # Fast path: C++ native byte-scan (~30× faster than Python sample)
    total_rows = native_row_count(raw_bytes) if HAS_NATIVE else None

    if total_rows is not None:
        logger.info(f"C++ native row count: {total_rows:,} rows, {file_size_mb:.1f} MB")
    else:
        # Fallback: read a small sample to estimate average bytes-per-row
        sample_limit = min(len(raw_bytes), 1024 * 1024)  # first 1MB
        sample_bytes = raw_bytes[:sample_limit]

        try:
            sample_df = pd.read_csv(
                io.BytesIO(sample_bytes),
                encoding=encoding,
                engine='python',
                nrows=5000,
                low_memory=True,
            )
            sample_rows = len(sample_df)
        except Exception:
            try:
                sample_df = pd.read_csv(
                    io.BytesIO(sample_bytes),
                    encoding='cp1252',
                    engine='python',
                    nrows=5000,
                    low_memory=True,
                )
                sample_rows = len(sample_df)
            except Exception:
                # Last resort: crude newline count on the sample
                sample_rows = max(sample_bytes.count(b'\n') - 1, 1)

        if sample_rows > 0 and sample_limit > 0:
            avg_bytes_per_row = sample_limit / sample_rows
            total_rows = int(len(raw_bytes) / avg_bytes_per_row)
        else:
            total_rows = 0

        logger.info(f"Chunk scan: {total_rows:,} rows, {file_size_mb:.1f} MB")

    # ── Step 2: If it actually fits in the sample, just load it all ──
    if total_rows <= sample_size:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, engine='pyarrow')
        except Exception:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)

        metadata = {
            'total_rows': len(df),
            'sample_rows': len(df),
            'columns': len(df.columns),
            'strategy': 'full_load',
            'file_size_mb': round(file_size_mb, 1),
            'sampled': False,
        }
        return df, metadata

    # ── Step 3: Streaming sample — head + random middle + tail ──
    # Unlike the previous approach, this NEVER holds the entire file in RAM.
    # Head chunks are kept as-is. Middle chunks are reservoir-sampled on the fly.
    # Only the last few chunks are retained for the tail.
    head_size = sample_size // 4          # 25% from start
    tail_size = sample_size // 4          # 25% from end
    middle_size = sample_size - head_size - tail_size  # 50% random from middle

    chunk_size = 50_000  # read 50k rows at a time

    try:
        reader = pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding=encoding,
            engine='python',  # python engine supports chunksize reliably
            chunksize=chunk_size,
            low_memory=True,
        )
    except Exception:
        # Fallback encoding
        reader = pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding='cp1252',
            engine='python',
            chunksize=chunk_size,
            low_memory=True,
        )

    chunks_head = []
    rows_collected_head = 0
    middle_reservoir = []       # reservoir-sampled rows from the middle
    middle_rows_seen = 0        # total middle rows seen (for reservoir sampling)
    tail_buffer = []            # rolling buffer of last N rows for the tail
    tail_buffer_size = 0
    chunk_index = 0
    rng = np.random.RandomState(42)

    for chunk in reader:
        n_rows = len(chunk)

        # ── Phase 1: Fill head ──
        if rows_collected_head < head_size:
            needed = head_size - rows_collected_head
            taken = min(n_rows, needed)
            chunks_head.append(chunk.head(taken))
            rows_collected_head += taken
            if taken >= n_rows:
                chunk_index += 1
                continue
            # Remainder of this chunk goes to middle processing
            chunk = chunk.iloc[taken:]
            n_rows = len(chunk)

        # ── Phase 2: Reservoir-sample middle rows ──
        # We use reservoir sampling so we never hold more than middle_size rows
        if len(middle_reservoir) < middle_size:
            # Still filling the reservoir
            needed = middle_size - len(middle_reservoir)
            if n_rows <= needed:
                middle_reservoir.append(chunk)
            else:
                middle_reservoir.append(chunk.head(needed))
                # Remaining rows: apply reservoir replacement
                remainder = chunk.iloc[needed:]
                for idx in range(len(remainder)):
                    middle_rows_seen += 1
                    j = rng.randint(0, middle_rows_seen)
                    if j < middle_size:
                        # Replace row j in the reservoir (pick from concatenated later)
                        pass  # Full row-level replacement is too slow; use chunk-level below
            middle_rows_seen += min(n_rows, needed)
        else:
            # Reservoir is full — probabilistically replace chunks
            middle_rows_seen += n_rows
            # Probability of keeping this chunk's sample: chunk_size / rows_seen
            keep_prob = chunk_size / middle_rows_seen
            if rng.random() < keep_prob:
                # Replace a random existing chunk in the reservoir
                replace_idx = rng.randint(0, len(middle_reservoir))
                middle_reservoir[replace_idx] = chunk.sample(
                    n=min(len(chunk), len(middle_reservoir[replace_idx])),
                    random_state=42,
                )

        # ── Phase 3: Rolling tail buffer ──
        # Keep only enough chunks at the end to fill tail_size rows
        tail_buffer.append(chunk.tail(min(n_rows, tail_size)))
        tail_buffer_size += min(n_rows, tail_size)
        # Evict old tail chunks if we have more than needed
        while len(tail_buffer) > 1 and tail_buffer_size - len(tail_buffer[0]) >= tail_size:
            tail_buffer_size -= len(tail_buffer[0])
            tail_buffer.pop(0)

        chunk_index += 1

    if not chunks_head and not middle_reservoir and not tail_buffer:
        raise ValueError("Could not read any data from the file.")

    # ── Step 4: Combine head + middle + tail ──
    # Trim middle reservoir to exact size
    if middle_reservoir:
        middle_df = pd.concat(middle_reservoir, ignore_index=True)
        if len(middle_df) > middle_size:
            middle_df = middle_df.sample(n=middle_size, random_state=42)
    else:
        middle_df = pd.DataFrame()

    # Trim tail buffer to exact size
    if tail_buffer:
        tail_df = pd.concat(tail_buffer, ignore_index=True)
        if len(tail_df) > tail_size:
            tail_df = tail_df.tail(tail_size)
    else:
        tail_df = pd.DataFrame()

    parts = []
    if chunks_head:
        parts.append(pd.concat(chunks_head, ignore_index=True))
    if len(middle_df) > 0:
        parts.append(middle_df)
    if len(tail_df) > 0:
        parts.append(tail_df)

    df = pd.concat(parts, ignore_index=True)

    # Drop exact duplicates that might occur from head/tail overlap on small files
    df = df.drop_duplicates().reset_index(drop=True)

    # Free intermediate memory
    del chunks_head, middle_reservoir, tail_buffer, middle_df, tail_df, parts

    metadata = {
        'total_rows': total_rows,
        'sample_rows': len(df),
        'columns': len(df.columns),
        'strategy': 'chunked_sample',
        'file_size_mb': round(file_size_mb, 1),
        'sampled': True,
        'head_rows': head_size,
        'middle_rows': middle_size,
        'tail_rows': tail_size,
    }

    logger.info(
        f"Chunk complete: {metadata['sample_rows']:,} rows sampled "
        f"from {total_rows:,} total ({metadata['strategy']})"
    )

    return df, metadata


# ══════════════════════════════════════════════════════
# Full Loading — Traditional Mode (engine='pyarrow')
# ══════════════════════════════════════════════════════

def load_csv_full(raw_bytes, encoding='utf-8'):
    """
    Load the entire CSV file using PyArrow engine for maximum speed.
    This is the "Traditional Mode" — loads everything into RAM.

    Args:
        raw_bytes: Raw file bytes
        encoding: File encoding

    Returns:
        tuple: (df, metadata_dict)
    """
    file_size_mb = get_file_size_mb(raw_bytes)

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, engine='pyarrow')
    except Exception:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding='cp1252', engine='pyarrow')
        except Exception:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)

    metadata = {
        'total_rows': len(df),
        'sample_rows': len(df),
        'columns': len(df.columns),
        'strategy': 'full_load',
        'file_size_mb': round(file_size_mb, 1),
        'sampled': False,
    }

    logger.info(f"Full load: {len(df):,} rows, {file_size_mb:.1f} MB")

    return df, metadata
