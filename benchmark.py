"""
benchmark.py
============
Timing utilities for comparing Pandas vs the DuckDB + Polars pipeline.
"""

import statistics
import time
from typing import Callable


def time_function(
    fn: Callable,
    fn_args: tuple = (),
    fn_kwargs: dict = None,
    warmup: int = 1,
    iterations: int = 5,
) -> dict:
    """
    Time a callable with warm-up runs discarded.

    Returns a dict with raw times, median, mean, std dev, min, and max.
    """
    fn_kwargs = fn_kwargs or {}

    for _ in range(warmup):
        fn(*fn_args, **fn_kwargs)

    times_ms = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn(*fn_args, **fn_kwargs)
        times_ms.append((time.perf_counter() - t0) * 1000)

    return {
        "times_ms": times_ms,
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.mean(times_ms),
        "stdev_ms": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "iterations": iterations,
    }


def compare_engines(
    pandas_fn: Callable,
    pipeline_fn: Callable,
    fn_kwargs: dict = None,
    warmup: int = 1,
    iterations: int = 5,
) -> dict:
    """
    Benchmark both engines with the same keyword arguments.
    Returns a dict with per-engine stats and a speedup factor.
    Speedup > 1 means the pipeline is faster than Pandas.
    """
    fn_kwargs = fn_kwargs or {}
    pandas_stats = time_function(pandas_fn, fn_kwargs=fn_kwargs, warmup=warmup, iterations=iterations)
    pipeline_stats = time_function(pipeline_fn, fn_kwargs=fn_kwargs, warmup=warmup, iterations=iterations)

    pipeline_ms = pipeline_stats["median_ms"]
    pandas_ms = pandas_stats["median_ms"]
    speedup = pandas_ms / pipeline_ms if pipeline_ms > 0 else 1.0

    return {
        "pandas": pandas_stats,
        "pipeline": pipeline_stats,
        "speedup": speedup,
        "pipeline_faster": speedup > 1.0,
    }
