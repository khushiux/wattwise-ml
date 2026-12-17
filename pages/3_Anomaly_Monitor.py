"""WattWise ML — Page 4: Context-Aware Anomaly Monitor."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.dashboard.charts import plot_anomaly_series
from wattwise.dashboard.helpers import (
    get_available_clients,
    get_config,
    load_cached_panel,
    resolve_panel_cache_path,
    run_client_anomaly_scoring,
)
from wattwise.explainability.anomaly_explanation import build_anomaly_alert_table


def main() -> None:
    """Render the Anomaly Monitor page."""
    st.set_page_config(page_title="Anomaly Monitor — WattWise ML", page_icon="🚨", layout="wide")
    st.title("🚨 Context-Aware Anomaly Monitor")
    st.caption(
        "Flags statistically unusual consumption patterns relative to validation baselines. "
        "Alerts require human investigation and do not confirm faults or theft."
    )

    config = get_config()
    cache_path, _ = resolve_panel_cache_path(config)
    panel_df = load_cached_panel(str(cache_path)) if cache_path else None
    clients = get_available_clients(panel_df)

    if cache_path is None or not clients:
        st.warning("No preprocessed cohort cache found. Run `python scripts/prepare_data.py` first.")
        return

    with st.sidebar:
        st.header("Detector Controls")
        default_idx = clients.index(config.default_client) if config.default_client in clients else 0
        selected_client = st.selectbox("Client ID", options=clients, index=default_idx)
        detector_choice = st.selectbox(
            "Anomaly Detector",
            options=["residual_mad", "isolation_forest"],
            format_func=lambda d: (
                "Context Residual MAD (Hour × Day-Type)"
                if d == "residual_mad"
                else "Multivariate Context Isolation Forest"
            ),
        )
        z_threshold = st.slider("Residual MAD Threshold (|Z|)", min_value=2.0, max_value=6.0, value=3.5, step=0.25)
        contamination = st.slider("Isolation Forest Contamination", min_value=0.005, max_value=0.05, value=0.01, step=0.005)

    try:
        with st.spinner("Scoring held-out test timeline..."):
            scores_dict = run_client_anomaly_scoring(
                parquet_path_str=str(cache_path),
                models_dir_str=str(config.models_dir),
                client_id=selected_client,
                z_threshold=float(z_threshold),
                contamination=float(contamination),
            )
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return

    scored_df = scores_dict[detector_choice].copy()
    scored_df["timestamp"] = pd.to_datetime(scored_df["timestamp"])

    min_d = scored_df["timestamp"].min().date()
    max_d = scored_df["timestamp"].max().date()
    d1, d2 = st.columns(2)
    start_d = d1.date_input("Test Window Start", value=min_d, min_value=min_d, max_value=max_d)
    end_d = d2.date_input("Test Window End", value=max_d, min_value=min_d, max_value=max_d)
    if start_d > end_d:
        st.error("Invalid date range: Start Date must be on or before End Date.")
        return

    view_df = scored_df[
        (scored_df["timestamp"].dt.date >= start_d) & (scored_df["timestamp"].dt.date <= end_d)
    ].copy()
    if view_df.empty:
        st.warning("No observations in the selected window.")
        return

    alerts_df = build_anomaly_alert_table(view_df)

    k1, k2, k3 = st.columns(3)
    k1.metric("Scored Intervals", f"{len(view_df):,}")
    k2.metric("Flagged Observations", f"{len(alerts_df):,}")
    k3.metric("Flag Rate", f"{100.0 * len(alerts_df) / len(view_df):.2f}%")

    st.plotly_chart(
        plot_anomaly_series(view_df, selected_client, detector_choice),
        width="stretch",
    )

    st.markdown("### Flagged Observation Log")
    if alerts_df.empty:
        st.success("No observations exceeded the configured anomaly threshold in this window.")
    else:
        st.dataframe(alerts_df, width="stretch", height=340)
        csv_bytes = alerts_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Alerts as CSV",
            data=csv_bytes,
            file_name=f"wattwise_alerts_{selected_client}_{detector_choice}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
