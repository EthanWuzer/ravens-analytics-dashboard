"""
engines/pipeline_engine.py
==========================
Velox-oriented pipeline engine: DuckDB handles SQL-based data access
with predicate pushdown, then passes an Apache Arrow table zero-copy to
Polars for DataFrame-level transforms.

All queries return a Polars DataFrame.
"""

import duckdb
import polars as pl
from data_loader import PARQUET_SQL


# Pipeline step descriptions shown in the dashboard's Pipeline View tab
PIPELINE_STEPS = {
    "revenue_by_event": [
        "DuckDB reads Parquet — GROUP BY EVENT_DESCRIPTION, SUM(GROSS_AMOUNT). "
        "Only two columns projected from disk (column pruning).",
        "Apache Arrow — zero-copy transfer of grouped result to Polars.",
        "Polars — sort descending, cast types, return.",
    ],
    "hourly_sales_timeline": [
        "DuckDB reads Parquet — predicate pushdown filters to the selected event "
        "before reading rows. Projects two columns: SALE_CLOSE_TIME, GROSS_AMOUNT.",
        "Apache Arrow — zero-copy transfer of filtered rows to Polars.",
        "Polars — truncate timestamps to 1-hour buckets, lazy group_by + agg, collect.",
    ],
    "top_n_items": [
        "DuckDB reads Parquet — GROUP BY STOCK_DESCRIPTION + optional ITEM_HIER_GROUP "
        "predicate; ORDER BY revenue DESC LIMIT N pushed to scan layer.",
        "Apache Arrow — zero-copy transfer of top-N aggregated result.",
        "Polars — final formatting and type casting.",
    ],
    "multidim_revenue": [
        "DuckDB reads Parquet — high-cardinality GROUP BY across EVENT_TYPE × "
        "ITEM_HIER_GROUP over all 3.86M rows; vectorised SIMD aggregation.",
        "Apache Arrow — zero-copy transfer of aggregated matrix to Polars.",
        "Polars — sort, format, return for heatmap pivot.",
    ],
    "cumulative_revenue": [
        "DuckDB reads Parquet — filters to selected event, then applies a SQL window "
        "function: SUM(GROSS_AMOUNT) OVER (ORDER BY ts ROWS UNBOUNDED PRECEDING). "
        "Window computed fully inside DuckDB's vectorised engine.",
        "Apache Arrow — zero-copy transfer of windowed result to Polars.",
        "Polars — final column selection and formatting.",
    ],
    "peak_hour_analysis": [
        "DuckDB reads Parquet — CTE 'hourly' groups all rows by event × hour; "
        "CTE 'ranked' applies RANK() OVER (PARTITION BY event ORDER BY revenue DESC). "
        "Both CTEs execute as one vectorised query plan.",
        "Apache Arrow — zero-copy transfer of ranked peaks to Polars.",
        "Polars — filter to rank = 1, sort by peak revenue, format for display.",
    ],
}


def revenue_by_event() -> pl.DataFrame:
    """Q1: Total revenue grouped by event. DuckDB GROUP BY → Polars sort."""
    con = duckdb.connect()
    arrow = con.execute(f"""
        SELECT EVENT_DESCRIPTION,
               SUM(CAST(GROSS_AMOUNT AS DOUBLE)) AS total_revenue,
               COUNT(*)                          AS transactions
        FROM   '{PARQUET_SQL}'
        WHERE  EVENT_DESCRIPTION IS NOT NULL
          AND  GROSS_AMOUNT IS NOT NULL
        GROUP  BY EVENT_DESCRIPTION
    """).arrow()
    return pl.from_arrow(arrow).sort("total_revenue", descending=True)


def hourly_sales_timeline(event: str) -> pl.DataFrame:
    """Q2: Revenue per hour for one event. DuckDB filter → Polars time bucketing."""
    con = duckdb.connect()
    arrow = con.execute(f"""
        SELECT TRY_CAST(SALE_CLOSE_TIME AS TIMESTAMP) AS ts,
               CAST(GROSS_AMOUNT AS DOUBLE)           AS gross_amount
        FROM   '{PARQUET_SQL}'
        WHERE  EVENT_DESCRIPTION = ?
          AND  SALE_CLOSE_TIME IS NOT NULL
          AND  GROSS_AMOUNT    IS NOT NULL
    """, [event]).arrow()
    return (
        pl.from_arrow(arrow)
        .drop_nulls("ts")
        .with_columns(pl.col("ts").dt.truncate("1h").alias("hour"))
        .group_by("hour")
        .agg(
            pl.col("gross_amount").sum().alias("total_revenue"),
            pl.len().alias("transactions"),
        )
        .sort("hour")
    )


def top_n_items(n: int = 20, category: str = None) -> pl.DataFrame:
    """Q3: Top N items by revenue with optional category filter."""
    cat_clause = "AND ITEM_HIER_GROUP = ?" if category else ""
    params = [category] if category else []
    con = duckdb.connect()
    arrow = con.execute(f"""
        SELECT STOCK_DESCRIPTION                       AS item,
               ITEM_HIER_GROUP                        AS category,
               SUM(CAST(GROSS_AMOUNT   AS DOUBLE))    AS total_revenue,
               SUM(CAST(UNIT_QUANTITY  AS DOUBLE))    AS units_sold
        FROM   '{PARQUET_SQL}'
        WHERE  STOCK_DESCRIPTION IS NOT NULL
          AND  GROSS_AMOUNT IS NOT NULL
          {cat_clause}
        GROUP  BY STOCK_DESCRIPTION, ITEM_HIER_GROUP
        ORDER  BY total_revenue DESC
        LIMIT  {int(n)}
    """, params).arrow()
    return pl.from_arrow(arrow)


def multidim_revenue() -> pl.DataFrame:
    """Q4: Revenue by EVENT_TYPE × ITEM_HIER_GROUP. High-cardinality GROUP BY in DuckDB."""
    con = duckdb.connect()
    arrow = con.execute(f"""
        SELECT EVENT_TYPE,
               ITEM_HIER_GROUP,
               SUM(CAST(GROSS_AMOUNT AS DOUBLE)) AS total_revenue,
               COUNT(*)                          AS transactions
        FROM   '{PARQUET_SQL}'
        WHERE  EVENT_TYPE      IS NOT NULL AND TRIM(EVENT_TYPE)      != ''
          AND  ITEM_HIER_GROUP IS NOT NULL AND TRIM(ITEM_HIER_GROUP) != ''
          AND  GROSS_AMOUNT    IS NOT NULL
        GROUP  BY EVENT_TYPE, ITEM_HIER_GROUP
        ORDER  BY total_revenue DESC
    """).arrow()
    return pl.from_arrow(arrow)


def cumulative_revenue(event: str) -> pl.DataFrame:
    """Q5: Running cumulative revenue over time for one event. DuckDB window function."""
    con = duckdb.connect()
    arrow = con.execute(f"""
        SELECT TRY_CAST(SALE_CLOSE_TIME AS TIMESTAMP)                AS ts,
               CAST(GROSS_AMOUNT AS DOUBLE)                          AS gross_amount,
               SUM(CAST(GROSS_AMOUNT AS DOUBLE)) OVER (
                   ORDER BY TRY_CAST(SALE_CLOSE_TIME AS TIMESTAMP)
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
               )                                                     AS cumulative_revenue
        FROM   '{PARQUET_SQL}'
        WHERE  EVENT_DESCRIPTION = ?
          AND  SALE_CLOSE_TIME IS NOT NULL
          AND  GROSS_AMOUNT    IS NOT NULL
          AND  CAST(GROSS_AMOUNT AS DOUBLE) > 0
        ORDER  BY ts
    """, [event]).arrow()
    return pl.from_arrow(arrow).drop_nulls("ts")


def peak_hour_analysis() -> pl.DataFrame:
    """Q6: Peak sales hour per event. DuckDB CTE + RANK() window → Polars filter."""
    con = duckdb.connect()
    arrow = con.execute(f"""
        WITH hourly AS (
            SELECT EVENT_DESCRIPTION,
                   DATE_TRUNC('hour', TRY_CAST(SALE_CLOSE_TIME AS TIMESTAMP)) AS hour,
                   SUM(CAST(GROSS_AMOUNT AS DOUBLE))                          AS hourly_revenue,
                   COUNT(*)                                                   AS transactions
            FROM   '{PARQUET_SQL}'
            WHERE  EVENT_DESCRIPTION IS NOT NULL
              AND  SALE_CLOSE_TIME   IS NOT NULL
              AND  GROSS_AMOUNT      IS NOT NULL
              AND  CAST(GROSS_AMOUNT AS DOUBLE) > 0
            GROUP  BY EVENT_DESCRIPTION,
                      DATE_TRUNC('hour', TRY_CAST(SALE_CLOSE_TIME AS TIMESTAMP))
        ),
        ranked AS (
            SELECT EVENT_DESCRIPTION,
                   hour,
                   hourly_revenue,
                   transactions,
                   RANK() OVER (
                       PARTITION BY EVENT_DESCRIPTION
                       ORDER BY hourly_revenue DESC
                   ) AS rnk
            FROM hourly
        )
        SELECT EVENT_DESCRIPTION,
               hour          AS peak_hour,
               hourly_revenue AS peak_revenue,
               transactions
        FROM   ranked
        WHERE  rnk = 1
        ORDER  BY peak_revenue DESC
    """).arrow()
    return (
        pl.from_arrow(arrow)
        .filter(pl.col("EVENT_DESCRIPTION").is_not_null())
    )
