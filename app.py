"""
app.py
======
Streamlit dashboard: DuckDB + Polars pipeline vs Pandas baseline.

Run with:
    python -m streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st

import benchmark
import engines.pandas_engine as pandas_engine
import engines.pipeline_engine as pipeline_engine
from data_loader import ensure_parquet, get_category_list, get_event_list, get_metadata

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ravens Analytics Dashboard",
    page_icon="🏈",
    layout="wide",
)

# ── Query catalogue ───────────────────────────────────────────────────────────
QUERIES = {
    "0. Overall Dashboard": "overall_dashboard",
    "1. Revenue by Event": "revenue_by_event",
    "2. Hourly Sales Timeline": "hourly_sales_timeline",
    "3. Top N Items by Revenue": "top_n_items",
    "4. Multi-dim Revenue Breakdown": "multidim_revenue",
    "5. Running Cumulative Revenue": "cumulative_revenue",
    "6. Peak Hour Analysis (showstopper)": "peak_hour_analysis",
}

QUERY_DESC = {
    "overall_dashboard": "All 6 queries at once — summary metrics, charts for every analysis, and a cross-query benchmark comparison.",
    "revenue_by_event": "Total gross revenue per event, sorted descending.",
    "hourly_sales_timeline": "Revenue and transaction volume bucketed by hour for a single event.",
    "top_n_items": "Top-N menu items by revenue, with optional category filter.",
    "multidim_revenue": "High-cardinality GROUP BY: revenue by event type × item category.",
    "cumulative_revenue": "Running cumulative revenue over time during a single event.",
    "peak_hour_analysis": "For every event, identify its peak sales hour and rank events by peak-hour revenue.",
}

QUERY_LABELS = {
    "revenue_by_event":      "Q1 Revenue by Event",
    "hourly_sales_timeline": "Q2 Hourly Timeline",
    "top_n_items":           "Q3 Top N Items",
    "multidim_revenue":      "Q4 Multi-dim Breakdown",
    "cumulative_revenue":    "Q5 Cumulative Revenue",
    "peak_hour_analysis":    "Q6 Peak Hour Analysis",
}


# ── One-time initialization (cached) ─────────────────────────────────────────
@st.cache_resource(show_spinner="Converting CSV -> Parquet (first run only)...")
def _init():
    info = ensure_parquet()
    meta = get_metadata()
    events = get_event_list()
    cats = get_category_list()
    return info, meta, events, cats


info, meta, events, categories = _init()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏈 Ravens Analytics")
    st.caption("DuckDB + Polars  vs  Pandas")
    st.divider()

    # Dataset stats
    st.subheader("Dataset")
    st.metric("Rows", f"{meta['row_count']:,}")
    c1, c2 = st.columns(2)
    c1.metric("CSV", f"{meta['csv_size_mb']:.0f} MB" if meta["csv_size_mb"] else "deleted")
    c2.metric("Parquet", f"{meta['parquet_size_mb']:.0f} MB")
    if meta["compression_ratio"]:
        st.caption(f"Columnar compression: **{meta['compression_ratio']:.1f}x** smaller")
    if info.get("conversion_time_s"):
        st.caption(f"Converted in {info['conversion_time_s']:.1f}s")
    st.divider()

    # Query selection
    st.subheader("Query")
    selected_label = st.selectbox("Select query", list(QUERIES.keys()))
    selected_query = QUERIES[selected_label]
    st.caption(QUERY_DESC[selected_query])
    st.divider()

    # Per-query parameters
    st.subheader("Parameters")
    params = {}
    if selected_query in ("hourly_sales_timeline", "cumulative_revenue", "overall_dashboard"):
        params["event"] = st.selectbox("Event (used for timeline queries)", events if events else ["No events found"])
    if selected_query == "top_n_items":
        params["n"] = st.slider("Top N items", min_value=5, max_value=50, value=20, step=5)
        cat_choice = st.selectbox("Category filter", ["All categories"] + categories)
        params["category"] = None if cat_choice == "All categories" else cat_choice

    st.divider()
    run_btn = st.button("▶ Run & Benchmark", type="primary", use_container_width=True)
    if selected_query == "overall_dashboard":
        st.caption("Runs all 6 queries · 1 warm-up + 3 timed iterations per engine.")
    else:
        st.caption("Runs 1 warm-up + 5 timed iterations per engine.")


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("Ravens Analytics — Velox-Oriented Dashboard")
st.markdown(
    "**DuckDB + Polars** pipeline (Apache Arrow zero-copy) vs **Pandas** baseline  |  "
    f"M&T Bank Stadium  |  {meta['row_count']:,} transaction records"
)

# ── Run & Benchmark ───────────────────────────────────────────────────────────
if run_btn:
    if selected_query == "overall_dashboard":
        with st.spinner("Running all 6 queries and benchmarking (this takes ~30–60 s)…"):
            event = params.get("event", events[0] if events else "")
            _ev = {"event": event}

            all_results = {
                "revenue_by_event":      pipeline_engine.revenue_by_event(),
                "hourly_sales_timeline": pipeline_engine.hourly_sales_timeline(event=event),
                "top_n_items":           pipeline_engine.top_n_items(n=20),
                "multidim_revenue":      pipeline_engine.multidim_revenue(),
                "cumulative_revenue":    pipeline_engine.cumulative_revenue(event=event),
                "peak_hour_analysis":    pipeline_engine.peak_hour_analysis(),
            }

            all_bench = {
                "revenue_by_event": benchmark.compare_engines(
                    pandas_engine.revenue_by_event, pipeline_engine.revenue_by_event,
                    fn_kwargs={}, iterations=3,
                ),
                "hourly_sales_timeline": benchmark.compare_engines(
                    pandas_engine.hourly_sales_timeline, pipeline_engine.hourly_sales_timeline,
                    fn_kwargs=_ev, iterations=3,
                ),
                "top_n_items": benchmark.compare_engines(
                    pandas_engine.top_n_items, pipeline_engine.top_n_items,
                    fn_kwargs={"n": 20}, iterations=3,
                ),
                "multidim_revenue": benchmark.compare_engines(
                    pandas_engine.multidim_revenue, pipeline_engine.multidim_revenue,
                    fn_kwargs={}, iterations=3,
                ),
                "cumulative_revenue": benchmark.compare_engines(
                    pandas_engine.cumulative_revenue, pipeline_engine.cumulative_revenue,
                    fn_kwargs=_ev, iterations=3,
                ),
                "peak_hour_analysis": benchmark.compare_engines(
                    pandas_engine.peak_hour_analysis, pipeline_engine.peak_hour_analysis,
                    fn_kwargs={}, iterations=3,
                ),
            }

            st.session_state.update(
                all_results=all_results,
                all_bench=all_bench,
                active_query="overall_dashboard",
                active_params=params.copy(),
            )
    else:
        with st.spinner("Running queries and benchmarking…"):
            p_fn = getattr(pandas_engine, selected_query)
            pl_fn = getattr(pipeline_engine, selected_query)

            pandas_result = p_fn(**params)
            pipeline_result = pl_fn(**params)

            bench = benchmark.compare_engines(
                pandas_fn=p_fn,
                pipeline_fn=pl_fn,
                fn_kwargs=params,
            )

            st.session_state.update(
                pandas_result=pandas_result,
                pipeline_result=pipeline_result,
                bench=bench,
                active_query=selected_query,
                active_params=params.copy(),
            )


# ── Render: Overall Dashboard ─────────────────────────────────────────────────
if (
    selected_query == "overall_dashboard"
    and st.session_state.get("active_query") == "overall_dashboard"
    and "all_results" in st.session_state
):
    all_res = st.session_state["all_results"]
    all_bench = st.session_state["all_bench"]
    active_params = st.session_state["active_params"]
    event = active_params.get("event", "")

    # Helper: Polars -> Pandas
    def _pd(r):
        return r.to_pandas() if hasattr(r, "to_pandas") else r

    q1_pd = _pd(all_res["revenue_by_event"])
    q2_pd = _pd(all_res["hourly_sales_timeline"])
    q3_pd = _pd(all_res["top_n_items"])
    q4_pd = _pd(all_res["multidim_revenue"])
    q5_pd = _pd(all_res["cumulative_revenue"])
    q6_pd = _pd(all_res["peak_hour_analysis"])

    tab_overview, tab_bench, tab_pipeline = st.tabs(
        ["📊 Overview", "⏱️ Benchmark Comparison", "🔧 Pipeline View"]
    )

    # ── Tab 1: Overview ───────────────────────────────────────────────────────
    with tab_overview:
        st.subheader("Stadium Revenue Overview")

        total_rev = q1_pd["total_revenue"].sum()
        total_txn = q1_pd["transactions"].sum()
        num_events = len(q1_pd)
        top_item = q3_pd.iloc[0]["item"] if len(q3_pd) > 0 else "—"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Revenue", f"${total_rev:,.0f}")
        m2.metric("Total Transactions", f"{int(total_txn):,}")
        m3.metric("Events", num_events)
        m4.metric("#1 Selling Item", top_item)

        st.divider()

        # Q1 and Q3 side by side
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Top 10 Events by Revenue**")
            fig1 = px.bar(
                q1_pd.head(10), x="total_revenue", y="EVENT_DESCRIPTION",
                orientation="h",
                color="total_revenue", color_continuous_scale="Blues",
                labels={"total_revenue": "Revenue ($)", "EVENT_DESCRIPTION": "Event"},
            )
            fig1.update_layout(
                yaxis={"categoryorder": "total ascending"},
                coloraxis_showscale=False,
                margin=dict(l=0, r=10, t=10, b=0),
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col_right:
            st.markdown("**Top 10 Items by Revenue**")
            fig3 = px.bar(
                q3_pd.head(10), x="total_revenue", y="item",
                orientation="h",
                color="category",
                labels={"total_revenue": "Revenue ($)", "item": "Item"},
            )
            fig3.update_layout(
                yaxis={"categoryorder": "total ascending"},
                margin=dict(l=0, r=10, t=10, b=0),
            )
            st.plotly_chart(fig3, use_container_width=True)

        st.divider()

        # Q6 peak hour
        st.markdown("**Peak-Hour Revenue by Event (Top 15)**")
        fig6 = px.bar(
            q6_pd.head(15), x="peak_revenue", y="EVENT_DESCRIPTION",
            orientation="h",
            color="peak_revenue", color_continuous_scale="Oranges",
            labels={"peak_revenue": "Peak-Hour Revenue ($)", "EVENT_DESCRIPTION": "Event"},
            hover_data=["peak_hour", "transactions"],
        )
        fig6.update_layout(
            yaxis={"categoryorder": "total ascending"},
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig6, use_container_width=True)

        st.divider()

        # Q4 heatmap
        st.markdown("**Revenue Heatmap: Event Type × Item Category**")
        pivot = q4_pd.pivot_table(
            index="EVENT_TYPE", columns="ITEM_HIER_GROUP",
            values="total_revenue", aggfunc="sum", fill_value=0,
        )
        pivot.columns = [c[:25] for c in pivot.columns]
        fig4 = px.imshow(
            pivot,
            labels=dict(x="Category", y="Event Type", color="Revenue ($)"),
            color_continuous_scale="Blues",
            aspect="auto",
        )
        fig4.update_xaxes(tickangle=45)
        st.plotly_chart(fig4, use_container_width=True)

        st.divider()

        # Q2 hourly timeline
        st.markdown(f"**Hourly Sales Timeline — {event}**")
        fig2 = px.line(
            q2_pd, x="hour", y="total_revenue",
            labels={"hour": "Hour", "total_revenue": "Revenue ($)"},
            markers=True,
        )
        fig2.add_bar(
            x=q2_pd["hour"], y=q2_pd["transactions"],
            name="Transactions", yaxis="y2", opacity=0.3,
        )
        fig2.update_layout(
            yaxis2=dict(title="Transactions", overlaying="y", side="right"),
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Q5 cumulative
        st.markdown(f"**Cumulative Revenue Build-up — {event}**")
        fig5 = px.area(
            q5_pd, x="ts", y="cumulative_revenue",
            labels={"ts": "Time", "cumulative_revenue": "Cumulative Revenue ($)"},
        )
        st.plotly_chart(fig5, use_container_width=True)
        if len(q5_pd) > 0:
            st.metric("Final Event Revenue", f"${q5_pd['cumulative_revenue'].iloc[-1]:,.2f}")

    # ── Tab 2: Benchmark Comparison ───────────────────────────────────────────
    with tab_bench:
        st.subheader("Cross-Query Benchmark Comparison")
        st.caption("1 warm-up discarded · 3 timed iterations per engine per query")

        bench_rows = []
        for qkey, label in QUERY_LABELS.items():
            b = all_bench[qkey]
            bench_rows.append({
                "Query": label,
                "Pandas (ms)": round(b["pandas"]["median_ms"], 1),
                "Pipeline (ms)": round(b["pipeline"]["median_ms"], 1),
                "Speedup": round(b["speedup"], 1),
                "Winner": "Pipeline" if b["pipeline_faster"] else "Pandas",
            })
        bench_df = pd.DataFrame(bench_rows)

        # Speedup bar chart
        fig_speed = px.bar(
            bench_df, x="Query", y="Speedup",
            color="Speedup",
            color_continuous_scale="RdYlGn",
            title="Pipeline Speedup vs Pandas Baseline (> 1x = pipeline faster)",
            text_auto=".1f",
        )
        fig_speed.add_hline(
            y=1, line_dash="dash", line_color="gray",
            annotation_text="Pandas baseline", annotation_position="bottom right",
        )
        fig_speed.update_layout(coloraxis_showscale=False, xaxis_tickangle=-15)
        st.plotly_chart(fig_speed, use_container_width=True)

        # Grouped time comparison
        bench_melt = bench_df.melt(
            id_vars="Query",
            value_vars=["Pandas (ms)", "Pipeline (ms)"],
            var_name="Engine", value_name="Median (ms)",
        )
        fig_time = px.bar(
            bench_melt, x="Query", y="Median (ms)", color="Engine",
            barmode="group",
            color_discrete_map={"Pandas (ms)": "#e05c5c", "Pipeline (ms)": "#3d9bc1"},
            title="Median Query Time (ms) — lower is better",
            text_auto=".1f",
        )
        fig_time.update_layout(xaxis_tickangle=-15)
        st.plotly_chart(fig_time, use_container_width=True)

        st.subheader("Summary Table")
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        avg_speedup = bench_df["Speedup"].mean()
        max_row = bench_df.loc[bench_df["Speedup"].idxmax()]
        st.info(
            f"Average speedup across all queries: **{avg_speedup:.1f}x**  |  "
            f"Largest gain: **{max_row['Query']}** at **{max_row['Speedup']:.1f}x**"
        )

    # ── Tab 3: Pipeline View ──────────────────────────────────────────────────
    with tab_pipeline:
        st.subheader("End-to-End Pipeline Architecture")
        st.markdown("""
        **How the DuckDB + Polars pipeline accelerates all 6 queries**

        Every query flows through the same two-engine columnar stack:

        | Engine | Role |
        |--------|------|
        | **DuckDB** | Reads Parquet with predicate pushdown & column pruning. Handles `GROUP BY`, window functions, CTEs — fully vectorised SIMD execution. |
        | **Apache Arrow** | Zero-copy columnar buffer passed from DuckDB to Polars. No serialisation, no copies. |
        | **Polars** | Lazy evaluation, SIMD aggregations, time-series bucketing, type-safe transforms. |
        | **Pandas** | Baseline — row-oriented, must materialise the full DataFrame before computing. |

        ---
        """)
        st.code("""
Parquet (columnar, snappy-compressed)
      │
      ▼
 ┌──────────┐   SQL (predicate pushdown, column pruning,
 │  DuckDB  │   GROUP BY, window functions, CTEs)
 └──────────┘
      │  Apache Arrow Table (zero-copy, same buffer)
      ▼
 ┌──────────┐   Lazy evaluation, SIMD aggregations,
 │  Polars  │   time-series bucketing, type casts
 └──────────┘
      │  Polars DataFrame
      ▼
 ┌──────────────┐
 │  Streamlit   │   Plotly visualisations
 └──────────────┘
        """, language="text")

        st.subheader("Per-Query Pipeline Steps")
        for qkey, label in QUERY_LABELS.items():
            with st.expander(label):
                for i, step in enumerate(pipeline_engine.PIPELINE_STEPS[qkey], 1):
                    engine_tag = "🟦 " if "DuckDB" in step else ("🟨 " if "Arrow" in step else "🟩 ")
                    st.markdown(f"**Step {i}** {engine_tag}— {step}")

# ── Render: Single Query ──────────────────────────────────────────────────────
elif (
    "pandas_result" in st.session_state
    and st.session_state.get("active_query") == selected_query
):
    p_result = st.session_state["pandas_result"]
    pl_result = st.session_state["pipeline_result"]
    bench = st.session_state["bench"]
    active_params = st.session_state["active_params"]

    tab_results, tab_bench, tab_pipeline = st.tabs(["📊 Results", "⏱️ Benchmark", "🔧 Pipeline View"])

    # ── Tab 1: Results ────────────────────────────────────────────────────────
    with tab_results:
        st.subheader(selected_label)
        st.caption("Results from the DuckDB + Polars pipeline:")

        pl_pd = pl_result.to_pandas() if hasattr(pl_result, "to_pandas") else pl_result

        if selected_query == "revenue_by_event":
            top20 = pl_pd.head(20)
            fig = px.bar(
                top20, x="total_revenue", y="EVENT_DESCRIPTION",
                orientation="h",
                labels={"total_revenue": "Total Revenue ($)", "EVENT_DESCRIPTION": "Event"},
                title="Top 20 Events by Gross Revenue",
                color="total_revenue",
                color_continuous_scale="Blues",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pl_result, use_container_width=True)

        elif selected_query == "hourly_sales_timeline":
            fig = px.line(
                pl_pd, x="hour", y="total_revenue",
                labels={"hour": "Hour", "total_revenue": "Revenue ($)"},
                title=f"Hourly Revenue — {active_params.get('event', '')}",
                markers=True,
            )
            fig.add_bar(x=pl_pd["hour"], y=pl_pd["transactions"], name="Transactions",
                        yaxis="y2", opacity=0.3)
            fig.update_layout(
                yaxis2=dict(title="Transactions", overlaying="y", side="right"),
                legend=dict(orientation="h"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pl_result, use_container_width=True)

        elif selected_query == "top_n_items":
            fig = px.bar(
                pl_pd, x="total_revenue", y="item",
                orientation="h",
                color="category",
                labels={"total_revenue": "Revenue ($)", "item": "Item"},
                title=f"Top {active_params.get('n', 20)} Items by Revenue",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pl_result, use_container_width=True)

        elif selected_query == "multidim_revenue":
            pivot = pl_pd.pivot_table(
                index="EVENT_TYPE", columns="ITEM_HIER_GROUP",
                values="total_revenue", aggfunc="sum", fill_value=0,
            )
            pivot.columns = [c[:25] for c in pivot.columns]
            fig = px.imshow(
                pivot,
                labels=dict(x="Category", y="Event Type", color="Revenue ($)"),
                title="Revenue Heatmap: Event Type × Item Category",
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pl_result, use_container_width=True)

        elif selected_query == "cumulative_revenue":
            fig = px.area(
                pl_pd, x="ts", y="cumulative_revenue",
                labels={"ts": "Time", "cumulative_revenue": "Cumulative Revenue ($)"},
                title=f"Revenue Build-up — {active_params.get('event', '')}",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Final Revenue", f"${pl_pd['cumulative_revenue'].iloc[-1]:,.2f}" if len(pl_pd) else "—")

        elif selected_query == "peak_hour_analysis":
            top15 = pl_pd.head(15)
            fig = px.bar(
                top15, x="peak_revenue", y="EVENT_DESCRIPTION",
                orientation="h",
                color="peak_revenue",
                color_continuous_scale="Oranges",
                labels={"peak_revenue": "Peak-Hour Revenue ($)", "EVENT_DESCRIPTION": "Event"},
                title="Events Ranked by Peak-Hour Revenue",
                hover_data=["peak_hour", "transactions"],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pl_result, use_container_width=True)

    # ── Tab 2: Benchmark ──────────────────────────────────────────────────────
    with tab_bench:
        st.subheader("Execution Time Comparison")
        st.caption(f"1 warm-up run discarded · {bench['pandas']['iterations']} timed iterations · warm OS page cache")

        speedup = bench["speedup"]
        if bench["pipeline_faster"]:
            st.success(f"⚡ Pipeline is **{speedup:.1f}x faster** than Pandas on this query")
        else:
            st.info(f"ℹ️ Pandas is **{1/speedup:.1f}x faster** on this query (pipeline overhead exceeds gain at this scale)")

        bench_df = pd.DataFrame({
            "Engine": ["Pandas (Baseline)", "DuckDB + Polars Pipeline"],
            "Median (ms)": [bench["pandas"]["median_ms"], bench["pipeline"]["median_ms"]],
            "Std Dev (ms)": [bench["pandas"]["stdev_ms"], bench["pipeline"]["stdev_ms"]],
        })
        fig = px.bar(
            bench_df, x="Engine", y="Median (ms)", error_y="Std Dev (ms)",
            color="Engine",
            color_discrete_map={
                "Pandas (Baseline)": "#e05c5c",
                "DuckDB + Polars Pipeline": "#3d9bc1",
            },
            title="Median Query Time (lower is better)",
            text_auto=".1f",
        )
        fig.update_layout(showlegend=False, yaxis_title="Time (ms)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Individual Run Times (ms)")
        runs_df = pd.DataFrame({
            "Run": list(range(1, len(bench["pandas"]["times_ms"]) + 1)),
            "Pandas": [round(t, 2) for t in bench["pandas"]["times_ms"]],
            "Pipeline": [round(t, 2) for t in bench["pipeline"]["times_ms"]],
        })
        st.dataframe(runs_df, use_container_width=True, hide_index=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pandas median", f"{bench['pandas']['median_ms']:.1f} ms")
        c2.metric("Pipeline median", f"{bench['pipeline']['median_ms']:.1f} ms",
                  delta=f"{bench['pipeline']['median_ms'] - bench['pandas']['median_ms']:.1f} ms",
                  delta_color="inverse")
        c3.metric("Pandas std dev", f"{bench['pandas']['stdev_ms']:.1f} ms")
        c4.metric("Pipeline std dev", f"{bench['pipeline']['stdev_ms']:.1f} ms")

    # ── Tab 3: Pipeline View ──────────────────────────────────────────────────
    with tab_pipeline:
        st.subheader("How the Pipeline Works")
        st.markdown("""
        **Architectural connection to Velox**

        Meta's Velox is a C++ vectorized execution engine that operates on columnar
        Apache Arrow data. DuckDB and Polars independently implement the same core
        principles: columnar storage, SIMD vectorisation, and Arrow as the interchange
        format. Data flows between DuckDB and Polars with **zero serialization overhead**
        — the same Arrow buffer is read by both engines.

        ---
        """)

        steps = pipeline_engine.PIPELINE_STEPS[selected_query]
        st.markdown(f"**Pipeline for: {selected_label}**")
        for i, step in enumerate(steps, 1):
            engine_tag = ""
            if "DuckDB" in step:
                engine_tag = "🟦 "
            elif "Arrow" in step:
                engine_tag = "🟨 "
            elif "Polars" in step:
                engine_tag = "🟩 "
            st.markdown(f"**Step {i}** {engine_tag}— {step}")

        st.markdown("""
        ---
        **Legend**
        - 🟦 **DuckDB** — SQL query engine, reads Parquet with predicate pushdown and column pruning
        - 🟨 **Apache Arrow** — columnar in-memory format, enables zero-copy engine handoff
        - 🟩 **Polars** — DataFrame engine, lazy evaluation, SIMD-accelerated aggregations
        """)

        st.subheader("Data Flow Diagram")
        st.code("""
Parquet file (columnar, compressed)
      │
      ▼
 ┌──────────┐   SQL query (predicate pushdown,
 │  DuckDB  │   column pruning, vectorised execution)
 └──────────┘
      │  Apache Arrow Table (zero-copy, in-memory)
      ▼
 ┌──────────┐   DataFrame transforms, lazy evaluation,
 │  Polars  │   SIMD aggregations, type-safe operations
 └──────────┘
      │  Polars DataFrame
      ▼
 ┌──────────────┐
 │  Streamlit   │   Visualisation via Plotly
 └──────────────┘
        """, language="text")

# ── Welcome screen ────────────────────────────────────────────────────────────
else:
    st.info("👈 Select a query and click **▶ Run & Benchmark** to get started.")
    st.markdown("""
    ### About this Dashboard

    This dashboard demonstrates a **Velox-oriented data pipeline** for analytical
    queries over 3.86 million stadium concession transactions from M&T Bank Stadium.

    | Component | Role |
    |---|---|
    | **DuckDB** | SQL engine — reads Parquet with predicate pushdown, handles GROUP BY, window functions, CTEs |
    | **Apache Arrow** | Zero-copy columnar interchange between DuckDB and Polars |
    | **Polars** | DataFrame engine — lazy evaluation, SIMD vectorisation, time-series transforms |
    | **Pandas** | Baseline — row-oriented, materialises full DataFrame before computing |

    The original 2.2 GB CSV is stored as **Parquet** (~{:.0f} MB), which
    columnar engines read **column-by-column** — only the columns each query needs are
    read from disk.

    **Select "0. Overall Dashboard"** to see all 6 queries and a cross-query benchmark comparison in one view.
    """.format(meta["parquet_size_mb"]))
