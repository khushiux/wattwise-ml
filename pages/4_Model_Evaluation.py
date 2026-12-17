"""WattWise ML — Page 5: Model Evaluation & Benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.dashboard.helpers import get_config, read_json_if_exists


def main() -> None:
    """Render the Model Evaluation page."""
    st.set_page_config(page_title="Model Evaluation — WattWise ML", page_icon="🧪", layout="wide")
    st.title("🧪 Model Evaluation & Benchmarks")
    st.caption(
        "Strictly separates Training/Validation selection, Held-Out Test evaluation, and Synthetic Anomaly benchmarks."
    )

    config = get_config()
    train_summary = read_json_if_exists(config.metrics_dir / "forecast_training_summary.json")
    eval_report = read_json_if_exists(config.metrics_dir / "forecast_evaluation_report.json")
    anom_report = read_json_if_exists(config.metrics_dir / "anomaly_evaluation_report.json")
    shap_summary = read_json_if_exists(config.metrics_dir / "shap_summary.json")

    if not train_summary:
        st.warning(
            "No training summary found at `reports/metrics/forecast_training_summary.json`. "
            "Run `python scripts/train_forecaster.py` first."
        )
        return

    split_dates = train_summary["split_dates"]
    st.markdown(
        f"**Primary Client:** `{train_summary['primary_client']}` · "
        f"**Best Model (by Validation RMSE):** `{train_summary['best_model_by_val_rmse']}`"
    )
    s1, s2, s3 = st.columns(3)
    s1.info(f"**Train (`{split_dates['n_train']:,}` rows):**\n{split_dates['train']}")
    s2.info(f"**Validation (`{split_dates['n_val']:,}` rows):**\n{split_dates['val']}")
    s3.info(f"**Held-Out Test (`{split_dates['n_test']:,}` rows):**\n{split_dates['test']}")

    st.markdown("### 1. 4-Family 1-Step Forecasting Comparison")
    val_df = pd.DataFrame(train_summary["validation_comparison"]).T.reset_index().rename(columns={"index": "model"})
    val_df["split"] = "Validation"
    test_df = pd.DataFrame(train_summary["test_comparison"]).T.reset_index().rename(columns={"index": "model"})
    test_df["split"] = "Held-Out Test"
    comp_df = pd.concat([val_df, test_df], ignore_index=True)

    fig_comp = px.bar(
        comp_df,
        x="model",
        y="mae_kw",
        color="split",
        barmode="group",
        title="Validation vs. Held-Out Test MAE (kW) Across All Model Families",
        labels={"model": "Model", "mae_kw": "MAE (kW)", "split": "Split"},
    )
    st.plotly_chart(fig_comp, width="stretch")
    st.dataframe(comp_df, width="stretch")

    unseen = train_summary.get("panel_unseen_clients_test", {})
    if unseen:
        st.markdown("### 2. Unseen-Client Generalization (Global Panel LightGBM)")
        st.dataframe(pd.DataFrame(unseen).T.reset_index().rename(columns={"index": "unseen_client"}), width="stretch")

    if eval_report:
        st.markdown("### 3. Forecast Uncertainty Calibration (Target 90% Coverage)")
        unc_rows = []
        for method_key in ("split_conformal", "cqr_lgbm", "aci_online"):
            row = dict(eval_report[method_key]["test"])
            row["split"] = "Held-Out Test"
            unc_rows.append(row)
        st.dataframe(pd.DataFrame(unc_rows), width="stretch")

        hourly_csv = config.metrics_dir / "hourly_forecast_and_uncertainty.csv"
        if hourly_csv.exists():
            hdf = pd.read_csv(hourly_csv)
            fig_w = px.line(
                hdf,
                x="hour",
                y=["sc_width_kw", "cqr_width_kw"],
                markers=True,
                title="90% Prediction Interval Width by Hour of Day (Split Conformal vs. Heteroscedastic CQR)",
                labels={"value": "Interval Width (kW)", "hour": "Hour of Day", "variable": "Method"},
            )
            st.plotly_chart(fig_w, width="stretch")

        ms_csv = config.metrics_dir / "multistep_backtest_summary.csv"
        if ms_csv.exists():
            ms_df = pd.read_csv(ms_csv)
            fig_ms = px.line(
                ms_df,
                x="horizon_minutes",
                y=["recursive_mae_kw", "direct_mae_kw", "seasonal_naive_24h_mae_kw"],
                markers=True,
                title="Walk-Forward Multi-Step Error vs. Horizon (24 Held-Out Test Origins)",
                labels={"horizon_minutes": "Horizon (Minutes Ahead)", "value": "MAE (kW)", "variable": "Strategy"},
            )
            st.plotly_chart(fig_ms, width="stretch")

    if anom_report:
        st.markdown("### 4. Anomaly Detection — Controlled Synthetic Injection Benchmark")
        st.warning(anom_report["synthetic_benchmark_disclaimer"])
        bench_df = pd.DataFrame(anom_report["synthetic_benchmark"]).T.reset_index(drop=True)
        st.dataframe(bench_df, width="stretch")
        real_mon = anom_report["real_held_out_test_monitoring"]
        st.caption(
            f"Real unlabeled test monitoring (`{real_mon['n_observations']:,}` rows): "
            f"Residual MAD flagged {real_mon['residual_mad_flagged_count']} ({real_mon['residual_mad_flagged_pct']}%), "
            f"Isolation Forest flagged {real_mon['isolation_forest_flagged_count']} ({real_mon['isolation_forest_flagged_pct']}%)."
        )

    if shap_summary:
        st.markdown("### 5. Global SHAP Feature Importance (Top Drivers)")
        g_df = pd.DataFrame(shap_summary["global_importance"])
        fig_s = px.bar(
            g_df.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title=f"Global Mean |SHAP| Importance ({shap_summary['model_label']})",
            labels={"mean_abs_shap": "Mean |SHAP| (kW)", "feature": "Feature"},
        )
        st.plotly_chart(fig_s, width="stretch")
        st.caption(shap_summary["disclaimer"])


if __name__ == "__main__":
    main()
