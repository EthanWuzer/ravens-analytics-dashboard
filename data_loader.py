"""
data_loader.py
==============
Handles CSV → Parquet conversion (one-time) and exposes path constants
and metadata helpers used by both engine modules.
"""

import os
import time

import duckdb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "ravensSCOREBOARD3.csv")
PARQUET_PATH = os.path.join(BASE_DIR, "ravensSCOREBOARD3.parquet")

# DuckDB requires forward-slash paths even on Windows
CSV_SQL = CSV_PATH.replace("\\", "/")
PARQUET_SQL = PARQUET_PATH.replace("\\", "/")


def ensure_parquet() -> dict:
    """
    Convert CSV to Parquet if not already done.
    Returns a dict with path info, sizes, and conversion time.
    CSV may be absent if already converted and deleted.
    """
    csv_exists = os.path.exists(CSV_PATH)
    csv_size_mb = os.path.getsize(CSV_PATH) / (1024 ** 2) if csv_exists else None

    if os.path.exists(PARQUET_PATH):
        parquet_size_mb = os.path.getsize(PARQUET_PATH) / (1024 ** 2)
        return {
            "parquet_path": PARQUET_PATH,
            "conversion_time_s": None,
            "csv_size_mb": csv_size_mb,
            "parquet_size_mb": parquet_size_mb,
            "already_existed": True,
        }

    if not csv_exists:
        raise FileNotFoundError(
            f"Neither Parquet nor CSV found. Expected one of:\n"
            f"  {PARQUET_PATH}\n  {CSV_PATH}"
        )

    print(f"Converting CSV ({csv_size_mb:.0f} MB) to Parquet...")
    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT * FROM read_csv_auto('{CSV_SQL}', ignore_errors=true)) "
        f"TO '{PARQUET_SQL}' (FORMAT PARQUET, COMPRESSION 'snappy')"
    )
    elapsed = time.perf_counter() - t0
    parquet_size_mb = os.path.getsize(PARQUET_PATH) / (1024 ** 2)

    print(f"Done in {elapsed:.1f}s  |  {csv_size_mb:.0f} MB -> {parquet_size_mb:.0f} MB "
          f"({csv_size_mb / parquet_size_mb:.1f}x compression)")
    return {
        "parquet_path": PARQUET_PATH,
        "conversion_time_s": elapsed,
        "csv_size_mb": csv_size_mb,
        "parquet_size_mb": parquet_size_mb,
        "already_existed": False,
    }


def get_metadata() -> dict:
    """Row count and file sizes. CSV size is None if the file has been deleted."""
    con = duckdb.connect()
    row_count = con.execute(f"SELECT COUNT(*) FROM '{PARQUET_SQL}'").fetchone()[0]
    csv_mb = os.path.getsize(CSV_PATH) / (1024 ** 2) if os.path.exists(CSV_PATH) else None
    parquet_mb = os.path.getsize(PARQUET_PATH) / (1024 ** 2)
    return {
        "row_count": row_count,
        "csv_size_mb": csv_mb,
        "parquet_size_mb": parquet_mb,
        "compression_ratio": (csv_mb / parquet_mb) if csv_mb else None,
    }


def get_event_list() -> list:
    """Sorted list of named events (excludes blank / very short entries)."""
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT DISTINCT EVENT_DESCRIPTION
        FROM '{PARQUET_SQL}'
        WHERE EVENT_DESCRIPTION IS NOT NULL
          AND LEN(TRIM(EVENT_DESCRIPTION)) > 4
        ORDER BY EVENT_DESCRIPTION
    """).fetchall()
    return [r[0] for r in rows]


def get_category_list() -> list:
    """Sorted list of non-empty item hierarchy groups."""
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT DISTINCT ITEM_HIER_GROUP
        FROM '{PARQUET_SQL}'
        WHERE ITEM_HIER_GROUP IS NOT NULL AND TRIM(ITEM_HIER_GROUP) != ''
        ORDER BY ITEM_HIER_GROUP
    """).fetchall()
    return [r[0] for r in rows]


if __name__ == "__main__":
    info = ensure_parquet()
    print(f"\nCSV size   : {info['csv_size_mb']:.1f} MB")
    print(f"Parquet size: {info['parquet_size_mb']:.1f} MB")
    if info["conversion_time_s"]:
        print(f"Converted in {info['conversion_time_s']:.1f}s")
    meta = get_metadata()
    print(f"Rows       : {meta['row_count']:,}")
    print(f"Compression: {meta['compression_ratio']:.1f}x")
