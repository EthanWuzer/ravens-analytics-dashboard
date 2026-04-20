# Ravens Analytics Dashboard

A Streamlit dashboard comparing two query engines — a **DuckDB + Polars pipeline** vs a **Pandas baseline** — on Baltimore Ravens concessions/scoreboard sales data.

Six analytical queries are benchmarked side-by-side:

| # | Query |
|---|-------|
| 1 | Revenue by Event |
| 2 | Hourly Sales Timeline |
| 3 | Top N Items by Revenue |
| 4 | Multi-dimensional Revenue Breakdown |
| 5 | Running Cumulative Revenue |
| 6 | Peak Hour Analysis |

## Prerequisites

- Python 3.10+
- The raw data file: `ravensSCOREBOARD3.csv` (or its pre-converted `ravensSCOREBOARD3.parquet`)

Place either file in the project root before running. The app converts CSV → Parquet automatically on first launch.

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Running the Dashboard

```bash
python -m streamlit run app.py
```

The app will open at `http://localhost:8501`. On the first run it converts the CSV to Parquet (takes ~30 s for a 2 GB file); subsequent launches are instant.

## Project Structure

```
dashboard/
├── app.py              # Streamlit UI — page layout, sidebar, charts
├── benchmark.py        # Timing utilities (warmup + N-iteration median)
├── data_loader.py      # CSV → Parquet conversion and metadata helpers
├── requirements.txt
└── engines/
    ├── pandas_engine.py    # Baseline: pure Pandas queries
    └── pipeline_engine.py  # Fast path: DuckDB SQL + Polars post-processing
```

## Testing

The benchmark module can be exercised directly:

```bash
# Verify Parquet conversion and print dataset stats
python data_loader.py
```

To run a quick engine comparison from a Python REPL or script:

```python
from data_loader import ensure_parquet
import engines.pandas_engine as pe
import engines.pipeline_engine as pipe
import benchmark

ensure_parquet()

result = benchmark.compare_engines(
    pandas_fn=pe.revenue_by_event,
    pipeline_fn=pipe.revenue_by_event,
)
print(f"Pipeline speedup: {result['speedup']:.2f}x")
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `duckdb` | In-process analytical SQL engine |
| `polars` | Fast DataFrame library (pipeline post-processing) |
| `pandas` | Baseline query engine |
| `pyarrow` | Parquet I/O |
| `streamlit` | Interactive web dashboard |
| `plotly` | Interactive charts |
