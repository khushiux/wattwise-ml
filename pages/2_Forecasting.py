"""WattWise ML — Page 3: Forecasting, Prediction Intervals & SHAP Explanations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.dashboard.charts import (
    plot_backtest_with_intervals,
    plot_future_recursive_rollout,
    plot_local_shap_waterfall,
)
from wattwise.dashboard.helpers import (
    compute_client_backtest_view,
    get_available_clients,
    get_client_series_df,
    get_config,
    load_cached_panel,
    resolve_panel_cache_path,
)
from wattwise.explainability.shap_explainer import explain_single_prediction
from wattwise.forecasting.predict import load_model_artifact, predict_recursive_horizon
from wattwise.forecasting.train import compute_regression_metrics


def main() -> None:
    """Render the interactive Forecasting page."""
    st.set_page_config(page_title="Forecasting — WattWise ML", page_icon="📈", layout="wide")
    st.title("📈 Electricity Demand Forecasting")
    st.caption(
        "Distinguishes 1-step historical backtesting (known past lags) from recursive multi-step future rollouts."
    )

    config = get_config()
    cache_path, _ = resolve_panel_cache_path(config)
    panel_df = load_cached_panel(str(cache_path)) if cache_path else None
    clients = get_available_clients(panel_df)

    if cache_path is None or not clients:
        st.warning("No preprocessed data cache found. Run `python scripts/prepare_data.py` first.")
        return

    with st.sidebar:
        st.header("Forecast Controls")
        default_idx = clients.index(config.default_client) if config.default_client in clients else 0
        selected_client = st.selectbox("Client ID", options=clients, index=default_idx)
        local_exists = (config.models_dir / f"local_lightgbm_{selected_client}.joblib").exists()
        model_options = ["auto"] + (["local_lightgbm"] if local_exists else []) + ["global_panel_lightgbm"]
        model_choice = st.selectbox("Model Selection", options=model_options)
        backtest_days = st.slider("Backtest Display Window (Days)", min_value=3, max_value=30, value=7)
        horizon_steps = st.select_slider(
            "Future Recursive Horizon",
            options=[4, 16, 32, 48, 96],
            value=96,
            format_func=lambda s: f"{s} steps ({s * 15 / 60:.1f} h)",
        )

    try:
        with st.spinner("Loading verified model artifacts and computing forecasts..."):
            bt = compute_client_backtest_view(
                parquet_path_str=str(cache_path),
                models_dir_str=str(config.models_dir),
                client_id=selected_client,
                model_choice=model_choice,
            )
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.info("To train models, run `python scripts/train_forecaster.py` and `python scripts/evaluate_models.py`.")
        return

    bt_df = bt["backtest_df"]
    metrics = compute_regression_metrics(
        bt_df["observed_kw"].to_numpy(), bt_df["predicted_kw"].to_numpy()
    )
    covered_pct = float(
        ((bt_df["observed_kw"] >= bt_df["lower_90_kw"]) & (bt_df["observed_kw"] <= bt_df["upper_90_kw"])).mean()
        * 100.0
    )

    tab_bt, tab_future, tab_shap = st.tabs(
        ["1. Historical Backtesting & Uncertainty", "2. Recursive Future Forecast", "3. Local SHAP Explanation"]
    )

    with tab_bt:
        st.info(
            "**One-Step-Ahead Historical Backtesting:** At each held-out test timestamp `t`, "
            "the model predicts `y_t` using only observed consumption up to `t - 1` (plus calendar time). "
            f"Intervals use **{bt['interval_method']}** calibrated strictly on the validation period."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test MAE", f"{metrics['mae_kw']:.2f} kW")
        m2.metric("Test RMSE", f"{metrics['rmse_kw']:.2f} kW")
        m3.metric("Test wMAPE", f"{metrics['wmape_pct']:.2f}%")
        m4.metric("90% PI Empirical Coverage", f"{covered_pct:.2f}%")

        tail_rows = min(len(bt_df), backtest_days * 96)
        st.plotly_chart(
            plot_backtest_with_intervals(
                bt_df.tail(tail_rows),
                selected_client,
                bt["model_name"],
                bt["interval_method"],
            ),
            width="stretch",
        )

    with tab_future:
        st.warning(
            "**Recursive Multi-Step Forecasting (`forecast_mode = recursive_multistep`):** "
            "Beyond the final observed timestamp, actual readings are unavailable. Step `t+1` is "
            "predicted first, then fed back into the lag/rolling buffer to predict `t+2`, and so on. "
            "Error can accumulate over longer horizons; intervals are not shown for recursive steps "
            "because multi-step conformal intervals were not separately calibrated."
        )
        client_series_df = get_client_series_df(str(cache_path), selected_client)
        hist_series = client_series_df.set_index("timestamp")["consumption_kw"].sort_index()
        model_obj, meta = load_model_artifact(Path(bt["model_path"]))
        rollout_df = predict_recursive_horizon(
            model_obj=model_obj,
            metadata=meta,
            history_series=hist_series,
            horizon_steps=horizon_steps,
            is_panel_ratio_model=bt["is_panel_model"],
        )
        st.plotly_chart(
            plot_future_recursive_rollout(
                client_series_df.tail(192),
                rollout_df,
                selected_client,
                bt["model_name"],
            ),
            width="stretch",
        )
        st.dataframe(rollout_df.head(24), width="stretch")

    with tab_shap:
        st.markdown("### Local Prediction Explanation (SHAP)")
        eval_features = bt["eval_features_test"]
        if eval_features.empty:
            st.warning("No test feature rows available for SHAP explanation.")
        else:
            ts_options = bt_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
            selected_pos = st.slider(
                "Select Held-Out Test Timestamp Index",
                min_value=0,
                max_value=len(ts_options) - 1,
                value=len(ts_options) - 1,
            )
            st.write(
                f"**Timestamp:** `{ts_options[selected_pos]}` | "
                f"**Observed:** `{bt_df.iloc[selected_pos]['observed_kw']:.2f} kW` | "
                f"**Predicted:** `{bt_df.iloc[selected_pos]['predicted_kw']:.2f} kW`"
            )
            model_obj, _ = load_model_artifact(Path(bt["model_path"]))
            try:
                expl = explain_single_prediction(model_obj, eval_features.iloc[[selected_pos]])
                st.plotly_chart(plot_local_shap_waterfall(expl.contributions), width="stretch")
                st.success(expl.narrative_summary)
                st.caption(expl.disclaimer)
            except TypeError as exc:
                st.info(f"SHAP explanation unavailable for this model type: {exc}")


if __name__ == "__main__":
    main()
