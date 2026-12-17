"""WattWise ML — Page 1: Overview & Platform Navigation."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise import __version__
from wattwise.dashboard.charts import plot_consumption_timeseries
from wattwise.dashboard.helpers import (
    get_available_clients,
    get_client_series_df,
    get_config,
    load_cached_panel,
    read_json_if_exists,
    resolve_panel_cache_path,
)


def main() -> None:
    """Render the WattWise ML Overview page."""
    st.set_page_config(page_title="WattWise ML — Overview", page_icon="⚡", layout="wide")
    config = get_config()

    st.title("⚡ WattWise ML")
    st.subheader("Explainable Electricity Demand Forecasting and Anomaly Detection Platform")
    st.caption(f"Version {__version__} · Research & Educational Prototype")

    st.info(
        "Research & Educational Prototype: WattWise ML analyzes historical smart-meter demand, "
        "produces calibrated forecasts, and flags statistical anomalies for review. It is not "
        "validated for live grid control, electricity theft detection, or automated fault diagnosis."
    )

    manifest = read_json_if_exists(config.data_raw_dir / "dataset_manifest.json")
    validation = read_json_if_exists(config.metrics_dir / "data_validation_report.json")
    cache_path, is_sample_subset = resolve_panel_cache_path(config)
    panel_df = load_cached_panel(str(cache_path)) if cache_path else None
    clients = get_available_clients(panel_df)

    st.markdown("### Dataset Source & Workspace Status")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Source", "UCI ID 321 (CC BY 4.0)" if (manifest or validation) else "Not Acquired")
    col2.metric(
        "Raw Grid Dimensions",
        f"{validation['n_rows']:,} × {validation['n_clients']}" if validation else "Not Validated",
    )
    cohort_label = f"{len(clients)} clients (hosted sample)" if is_sample_subset else f"{len(clients)} clients"
    col3.metric("Preprocessed Cohort", cohort_label if clients else "0 clients")
    model_files = [
        p for p in config.models_dir.iterdir() if p.is_file() and p.suffix == ".joblib"
    ]
    col4.metric("Trained Model Artifacts", len(model_files))

    if is_sample_subset:
        st.caption(
            "Running on the lightweight hosted subset (`data/sample/demo_cohort.parquet`, 5 real UCI clients). "
            "Run `python scripts/prepare_data.py` locally to inspect the full 21-client cohort."
        )

    if panel_df is None or not clients:
        st.warning(
            "Preprocessed cohort cache not found at `data/processed/panel_cohort.parquet`. "
            "Run `python scripts/inspect_data.py --download --validate`, `python scripts/run_eda.py`, "
            "and `python scripts/prepare_data.py` to populate the dashboard."
        )
    else:
        default_idx = clients.index(config.default_client) if config.default_client in clients else 0
        selected_client = st.selectbox("Inspect Cohort Client", options=clients, index=default_idx)
        client_df = get_client_series_df(str(cache_path), selected_client)

        if not client_df.empty:
            c_min = client_df["timestamp"].min().strftime("%Y-%m-%d")
            c_max = client_df["timestamp"].max().strftime("%Y-%m-%d")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Active Historical Window", f"{c_min} → {c_max}")
            s2.metric("Mean Demand", f"{client_df['consumption_kw'].mean():,.2f} kW")
            s3.metric("Median Demand", f"{client_df['consumption_kw'].median():,.2f} kW")
            s4.metric("Peak Demand", f"{client_df['consumption_kw'].max():,.2f} kW")

            st.plotly_chart(
                plot_consumption_timeseries(client_df, selected_client, resample_rule="D"),
                width="stretch",
            )

    st.markdown("### Quick Navigation")
    n1, n2, n3, n4, n5 = st.columns(5)
    with n1:
        st.page_link("pages/1_Data_Explorer.py", label="Data Explorer", icon="📊")
    with n2:
        st.page_link("pages/2_Forecasting.py", label="Forecasting", icon="📈")
    with n3:
        st.page_link("pages/3_Anomaly_Monitor.py", label="Anomaly Monitor", icon="🚨")
    with n4:
        st.page_link("pages/4_Model_Evaluation.py", label="Model Evaluation", icon="🧪")
    with n5:
        st.page_link("pages/5_About.py", label="About & Limits", icon="📘")


if __name__ == "__main__":
    main()
