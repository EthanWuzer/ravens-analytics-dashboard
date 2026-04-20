"""
engines/pandas_engine.py
========================
Baseline engine: all 6 queries implemented in pure Pandas.
Each function reads from Parquet and returns a DataFrame.
"""

import pandas as pd
from data_loader import PARQUET_PATH


def revenue_by_event() -> pd.DataFrame:
    """Q1: Total revenue grouped by event, sorted descending."""
    df = pd.read_parquet(PARQUET_PATH, columns=["EVENT_DESCRIPTION", "GROSS_AMOUNT"])
    df["GROSS_AMOUNT"] = pd.to_numeric(df["GROSS_AMOUNT"], errors="coerce")
    return (
        df.groupby("EVENT_DESCRIPTION", dropna=True)["GROSS_AMOUNT"]
        .sum()
        .reset_index()
        .rename(columns={"GROSS_AMOUNT": "total_revenue"})
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )


def hourly_sales_timeline(event: str) -> pd.DataFrame:
    """Q2: Revenue and transaction count bucketed by hour for one event."""
    df = pd.read_parquet(
        PARQUET_PATH,
        columns=["EVENT_DESCRIPTION", "SALE_CLOSE_TIME", "GROSS_AMOUNT"],
    )
    df = df[df["EVENT_DESCRIPTION"] == event].copy()
    df["GROSS_AMOUNT"] = pd.to_numeric(df["GROSS_AMOUNT"], errors="coerce")
    df["SALE_CLOSE_TIME"] = pd.to_datetime(df["SALE_CLOSE_TIME"], errors="coerce")
    df = df.dropna(subset=["SALE_CLOSE_TIME"])
    df["hour"] = df["SALE_CLOSE_TIME"].dt.floor("h")
    return (
        df.groupby("hour")
        .agg(total_revenue=("GROSS_AMOUNT", "sum"), transactions=("GROSS_AMOUNT", "count"))
        .reset_index()
        .sort_values("hour")
    )


def top_n_items(n: int = 20, category: str = None) -> pd.DataFrame:
    """Q3: Top N items by revenue, with optional category filter."""
    cols = ["STOCK_DESCRIPTION", "ITEM_HIER_GROUP", "GROSS_AMOUNT", "UNIT_QUANTITY"]
    df = pd.read_parquet(PARQUET_PATH, columns=cols)
    df["GROSS_AMOUNT"] = pd.to_numeric(df["GROSS_AMOUNT"], errors="coerce")
    df["UNIT_QUANTITY"] = pd.to_numeric(df["UNIT_QUANTITY"], errors="coerce")
    if category:
        df = df[df["ITEM_HIER_GROUP"] == category]
    return (
        df.groupby("STOCK_DESCRIPTION", dropna=True)
        .agg(total_revenue=("GROSS_AMOUNT", "sum"), units_sold=("UNIT_QUANTITY", "sum"))
        .nlargest(n, "total_revenue")
        .reset_index()
        .rename(columns={"STOCK_DESCRIPTION": "item"})
    )


def multidim_revenue() -> pd.DataFrame:
    """Q4: Revenue by event type × item category (high-cardinality groupby)."""
    cols = ["EVENT_TYPE", "ITEM_HIER_GROUP", "GROSS_AMOUNT"]
    df = pd.read_parquet(PARQUET_PATH, columns=cols)
    df["GROSS_AMOUNT"] = pd.to_numeric(df["GROSS_AMOUNT"], errors="coerce")
    df = df[df["EVENT_TYPE"].notna() & (df["EVENT_TYPE"] != "")]
    df = df[df["ITEM_HIER_GROUP"].notna() & (df["ITEM_HIER_GROUP"] != "")]
    return (
        df.groupby(["EVENT_TYPE", "ITEM_HIER_GROUP"], dropna=True)
        .agg(total_revenue=("GROSS_AMOUNT", "sum"), transactions=("GROSS_AMOUNT", "count"))
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )


def cumulative_revenue(event: str) -> pd.DataFrame:
    """Q5: Running cumulative revenue over time for one event."""
    cols = ["EVENT_DESCRIPTION", "SALE_CLOSE_TIME", "GROSS_AMOUNT"]
    df = pd.read_parquet(PARQUET_PATH, columns=cols)
    df = df[df["EVENT_DESCRIPTION"] == event].copy()
    df["GROSS_AMOUNT"] = pd.to_numeric(df["GROSS_AMOUNT"], errors="coerce").fillna(0)
    df["SALE_CLOSE_TIME"] = pd.to_datetime(df["SALE_CLOSE_TIME"], errors="coerce")
    df = df.dropna(subset=["SALE_CLOSE_TIME"]).sort_values("SALE_CLOSE_TIME")
    df["cumulative_revenue"] = df["GROSS_AMOUNT"].cumsum()
    return df[["SALE_CLOSE_TIME", "GROSS_AMOUNT", "cumulative_revenue"]].reset_index(drop=True)


def peak_hour_analysis() -> pd.DataFrame:
    """Q6: For each event, find its peak sales hour and rank events by peak revenue."""
    cols = ["EVENT_DESCRIPTION", "SALE_CLOSE_TIME", "GROSS_AMOUNT"]
    df = pd.read_parquet(PARQUET_PATH, columns=cols)
    df["GROSS_AMOUNT"] = pd.to_numeric(df["GROSS_AMOUNT"], errors="coerce")
    df["SALE_CLOSE_TIME"] = pd.to_datetime(df["SALE_CLOSE_TIME"], errors="coerce")
    df = df.dropna(subset=["SALE_CLOSE_TIME"])
    df = df[df["GROSS_AMOUNT"] > 0]
    df["hour"] = df["SALE_CLOSE_TIME"].dt.floor("h")
    hourly = (
        df.groupby(["EVENT_DESCRIPTION", "hour"])["GROSS_AMOUNT"]
        .sum()
        .reset_index()
        .rename(columns={"GROSS_AMOUNT": "hourly_revenue"})
    )
    peak_idx = hourly.groupby("EVENT_DESCRIPTION")["hourly_revenue"].idxmax()
    peaks = (
        hourly.loc[peak_idx]
        .rename(columns={"hour": "peak_hour", "hourly_revenue": "peak_revenue"})
        .sort_values("peak_revenue", ascending=False)
        .reset_index(drop=True)
    )
    return peaks
