"""WattWise ML — Page 2: Interactive Data Explorer."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.dashboard.charts import (
    plot_consumption_timeseries,
    plot_dow_hour_heatmap,
    plot_hourly_weekday_weekend_profile,
)
from wattwise.dashboard.helpers import (
    get_available_clients,
    get_client_series_df,
    get_config,
    load_cached_panel,
    load_eda_client_table,
    resolve_panel_cache_path,
)


def main() -> None:
    """Render the interactive Data Explorer page."""
    st.set_page_config(page_title="Data Explorer — WattWise ML", page_icon="📊", layout="wide")
    st.title("📊 Data Explorer")
    st.caption("Inspect historical electricity consumption, daily/weekly profiles, and data quality.")

    config = get_config()
    cache_path, _ = resolve_panel_cache_path(config)
    panel_df = load_cached_panel(str(cache_path)) if cache_path else None
    clients = get_available_clients(panel_df)

    if cache_path is None or not clients:
        st.warning("No preprocessed cohort cache found. Run `python scripts/prepare_data.py` first.")
        return

    with st.sidebar:
        st.header("Explorer Controls")
        default_idx = clients.index(config.default_client) if config.default_client in clients else 0
        selected_client = st.selectbox("Client ID", options=clients, index=default_idx)
        resample_rule = st.radio(
            "Chart Resolution",
            options=["15min", "1h", "D"],
            index=1,
            format_func=lambda r: {"15min": "15-Minute Raw", "1h": "Hourly Mean", "D": "Daily Mean"}[r],
        )

    client_df = get_client_series_df(str(cache_path), selected_client)
    min_date = client_df["timestamp"].min().date()
    max_date = client_df["timestamp"].max().date()

    c1, c2 = st.columns(2)
    start_date = c1.date_input("Start Date", value=max(min_date, (client_df["timestamp"].max() - pd.Timedelta(days=90)).date()), min_value=min_date, max_value=max_date)
    end_date = c2.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)

    if start_date > end_date:
        st.error("Invalid date range: Start Date must be on or before End Date.")
        return

    mask = (client_df["timestamp"].dt.date >= start_date) & (client_df["timestamp"].dt.date <= end_date)
    filtered = client_df.loc[mask].copy()

    if filtered.empty:
        st.warning("No observations fall inside the selected date range.")
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observations", f"{len(filtered):,}")
    m2.metric("Mean (kW)", f"{filtered['consumption_kw'].mean():,.2f}")
    m3.metric("Std Dev (kW)", f"{filtered['consumption_kw'].std():,.2f}")
    m4.metric("Zero Readings", f"{(filtered['consumption_kw'] == 0).mean() * 100:.2f}%")
    m5.metric("Raw Missing", f"{int(filtered['is_missing_raw'].sum())}")

    st.plotly_chart(
        plot_consumption_timeseries(filtered, selected_client, resample_rule=resample_rule),
        width="stretch",
    )

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            plot_hourly_weekday_weekend_profile(filtered, selected_client),
            width="stretch",
        )
    with p2:
        st.plotly_chart(
            plot_dow_hour_heatmap(filtered, selected_client),
            width="stretch",
        )

    st.markdown("### Descriptive Statistics (Selected Window)")
    desc = filtered["consumption_kw"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    st.dataframe(desc.to_frame(name="Consumption (kW)").T, width="stretch")

    eda_csv = load_eda_client_table(str(config.metrics_dir / "client_eda_summary.csv"))
    if eda_csv is not None:
        with st.expander("Full 370-Client UCI Dataset Summary (From Phase 3 EDA)"):
            st.dataframe(eda_csv, width="stretch", height=320)


if __name__ == "__main__":
    main()
