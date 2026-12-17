"""Comprehensive forecasting evaluation, walk-forward backtesting, and diagnostic plots."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wattwise.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, build_forecasting_features, get_feature_columns
from wattwise.data.preprocessing import split_chronological
from wattwise.forecasting.predict import (
    load_model_artifact,
    predict_direct_horizon,
    predict_one_step,
    predict_recursive_horizon,
)
from wattwise.forecasting.train import compute_regression_metrics
from wattwise.forecasting.uncertainty import (
    apply_adaptive_conformal_inference,
    apply_cqr_intervals,
    apply_split_conformal,
    evaluate_interval_metrics,
    fit_cqr_quantile_models,
    fit_split_conformal_radius,
    save_cqr_artifacts,
)

logger = logging.getLogger("wattwise.forecasting.evaluation")


def run_walk_forward_multistep_backtest(
    client_series: pd.Series,
    test_start_ts: pd.Timestamp,
    local_model_path: Path,
    direct_model_paths: dict[int, Path],
    n_origins: int = 24,
    horizon_steps: int = 96,
) -> pd.DataFrame:
    """Compare Recursive LightGBM vs. Direct LightGBM vs. Seasonal-Naive across test origins.

    Spreads ``n_origins`` forecast origins evenly across the held-out test set
    and evaluates error at lead times ``h in {1, 4, 24, 48, 96}``.
    """
    local_model, local_meta = load_model_artifact(local_model_path)
    direct_models = {h: load_model_artifact(p) for h, p in direct_model_paths.items()}

    clean_series = client_series.sort_index().dropna()
    test_indices = np.where(clean_series.index >= test_start_ts)[0]
    eligible = [idx for idx in test_indices if idx >= 672 and idx + horizon_steps < len(clean_series)]
    if not eligible:
        raise ValueError("Insufficient test history for walk-forward multi-step backtest.")

    pick_positions = np.linspace(0, len(eligible) - 1, num=min(n_origins, len(eligible)), dtype=int)
    origin_indices = [eligible[p] for p in np.unique(pick_positions)]

    eval_horizons = sorted(set([1] + list(direct_models.keys())))
    rows: list[dict[str, object]] = []

    # Build origin feature table once so direct models can query exact origin rows
    panel_df = pd.DataFrame(
        {
            "timestamp": clean_series.index,
            "client_id": local_meta.client_scope,
            "consumption_kw": clean_series.to_numpy(dtype=np.float64),
        }
    )
    feat_all = build_forecasting_features(
        panel_df,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=False,
    ).set_index("timestamp")

    for orig_idx in origin_indices:
        # Origin observation is clean_series.iloc[orig_idx - 1]; step h=1 predicts clean_series.iloc[orig_idx]
        hist_slice = clean_series.iloc[:orig_idx]
        rec_df = predict_recursive_horizon(
            local_model,
            local_meta,
            hist_slice,
            horizon_steps=horizon_steps,
        )
        origin_ts_row = clean_series.index[orig_idx]
        origin_feat_row = feat_all.loc[[origin_ts_row]].reset_index()

        for h in eval_horizons:
            target_ts = clean_series.index[orig_idx + h - 1]
            actual_kw = float(clean_series.iloc[orig_idx + h - 1])
            rec_kw = float(rec_df.iloc[h - 1]["predicted_kw"])
            naive_24h_kw = float(clean_series.iloc[orig_idx + h - 1 - 96])

            if h == 1:
                dir_kw = rec_kw
            else:
                d_mod, d_meta = direct_models[h]
                dir_kw = predict_direct_horizon(d_mod, d_meta, origin_feat_row, target_ts)

            rows.append(
                {
                    "origin_ts": clean_series.index[orig_idx - 1],
                    "horizon_step": h,
                    "horizon_minutes": h * 15,
                    "actual_kw": actual_kw,
                    "recursive_lgbm_kw": rec_kw,
                    "direct_lgbm_kw": dir_kw,
                    "seasonal_naive_24h_kw": naive_24h_kw,
                }
            )

    return pd.DataFrame(rows)


def run_full_forecast_evaluation(
    panel_df: pd.DataFrame,
    models_dir: Path,
    figures_dir: Path,
    metrics_dir: Path,
    primary_client: str = "MT_309",
    dataset_sha256: str = "",
    alpha: float = 0.10,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run complete evaluation: point models, hourly errors, walk-forward rollout, CQR & ACI."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    client_raw = panel_df[panel_df["client_id"] == primary_client].copy()
    feat_df = build_forecasting_features(
        client_raw,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    split = split_chronological(feat_df, train_frac=0.70, val_frac=0.15)
    feature_cols = get_feature_columns(feat_df)

    X_train = split.train[feature_cols]
    y_train = split.train["consumption_kw"].to_numpy(dtype=np.float64)
    X_val = split.val[feature_cols]
    y_val = split.val["consumption_kw"].to_numpy(dtype=np.float64)
    X_test = split.test[feature_cols]
    y_test = split.test["consumption_kw"].to_numpy(dtype=np.float64)

    # Load primary local LightGBM for residual / CQR / ACI evaluation
    lgbm_path = models_dir / f"local_lightgbm_{primary_client}.joblib"
    lgbm_model, lgbm_meta = load_model_artifact(lgbm_path)
    val_pred = predict_one_step(lgbm_model, lgbm_meta, split.val)
    test_pred = predict_one_step(lgbm_model, lgbm_meta, split.test)

    # 1. Split Conformal (baseline constant-width)
    sc_radius = fit_split_conformal_radius(y_val, val_pred, alpha=alpha)
    sc_val_lo, sc_val_hi = apply_split_conformal(val_pred, sc_radius)
    sc_test_lo, sc_test_hi = apply_split_conformal(test_pred, sc_radius)
    sc_val_metrics = evaluate_interval_metrics(y_val, sc_val_lo, sc_val_hi, alpha, "split_conformal")
    sc_test_metrics = evaluate_interval_metrics(y_test, sc_test_lo, sc_test_hi, alpha, "split_conformal")

    # 2. CQR (Heteroscedastic Conformalized Quantile Regression)
    q_low_m, q_high_m, q_cqr = fit_cqr_quantile_models(
        X_train, y_train, X_val, y_val, alpha=alpha, seed=random_seed
    )
    cqr_val_lo, cqr_val_hi = apply_cqr_intervals(q_low_m, q_high_m, X_val, q_cqr)
    cqr_test_lo, cqr_test_hi = apply_cqr_intervals(q_low_m, q_high_m, X_test, q_cqr)
    cqr_val_metrics = evaluate_interval_metrics(y_val, cqr_val_lo, cqr_val_hi, alpha, "cqr_lgbm")
    cqr_test_metrics = evaluate_interval_metrics(y_test, cqr_test_lo, cqr_test_hi, alpha, "cqr_lgbm")

    save_cqr_artifacts(
        q_low_model=q_low_m,
        q_high_model=q_high_m,
        q_cqr=q_cqr,
        split_conformal_radius=sc_radius,
        alpha=alpha,
        models_dir=models_dir,
        primary_client=primary_client,
        dataset_sha256=dataset_sha256,
        train_period=f"{split.train_start} to {split.train_end}",
        val_period=f"{split.val_start} to {split.val_end}",
        feature_names=feature_cols,
        random_seed=random_seed,
        val_cqr_metrics=cqr_val_metrics,
    )

    # 3. ACI (Online Adaptive Conformal Inference on test stream)
    val_abs_res = np.abs(y_val - val_pred)
    aci_lo, aci_hi, aci_alphas = apply_adaptive_conformal_inference(
        y_stream=y_test,
        y_pred_stream=test_pred,
        init_abs_residuals=val_abs_res,
        alpha=alpha,
        gamma=0.02,
        window=672,
    )
    aci_test_metrics = evaluate_interval_metrics(y_test, aci_lo, aci_hi, alpha, "aci_online")

    # 4. Hourly Error & Uncertainty Breakdown on Test
    test_eval_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(split.test["timestamp"]),
            "hour": split.test["hour"].to_numpy(),
            "actual_kw": y_test,
            "pred_kw": test_pred,
            "abs_err_kw": np.abs(y_test - test_pred),
            "sc_width_kw": sc_test_hi - sc_test_lo,
            "sc_covered": ((y_test >= sc_test_lo) & (y_test <= sc_test_hi)).astype(float),
            "cqr_lo_kw": cqr_test_lo,
            "cqr_hi_kw": cqr_test_hi,
            "cqr_width_kw": cqr_test_hi - cqr_test_lo,
            "cqr_covered": ((y_test >= cqr_test_lo) & (y_test <= cqr_test_hi)).astype(float),
        }
    )
    hourly_summary = (
        test_eval_df.groupby("hour")
        .agg(
            mae_kw=("abs_err_kw", "mean"),
            sc_width_kw=("sc_width_kw", "mean"),
            sc_coverage_pct=("sc_covered", lambda s: float(s.mean() * 100.0)),
            cqr_width_kw=("cqr_width_kw", "mean"),
            cqr_coverage_pct=("cqr_covered", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
    )
    hourly_summary.to_csv(metrics_dir / "hourly_forecast_and_uncertainty.csv", index=False)

    # 5. Walk-Forward Recursive vs Direct Multi-Step Backtest
    client_series = (
        client_raw.set_index("timestamp")["consumption_kw"].sort_index()
    )
    direct_paths = {
        h: models_dir / f"direct_lightgbm_{primary_client}_h{h}.joblib"
        for h in (4, 24, 48, 96)
        if (models_dir / f"direct_lightgbm_{primary_client}_h{h}.joblib").exists()
    }
    backtest_df = run_walk_forward_multistep_backtest(
        client_series=client_series,
        test_start_ts=pd.Timestamp(split.test_start),
        local_model_path=lgbm_path,
        direct_model_paths=direct_paths,
        n_origins=24,
        horizon_steps=96,
    )
    horizon_summary_rows = []
    for h_step, grp in backtest_df.groupby("horizon_step"):
        y_a = grp["actual_kw"].to_numpy()
        naive_m = compute_regression_metrics(y_a, grp["seasonal_naive_24h_kw"].to_numpy())
        rec_m = compute_regression_metrics(y_a, grp["recursive_lgbm_kw"].to_numpy())
        dir_m = compute_regression_metrics(y_a, grp["direct_lgbm_kw"].to_numpy())
        horizon_summary_rows.append(
            {
                "horizon_step": int(h_step),
                "horizon_minutes": int(h_step * 15),
                "recursive_mae_kw": rec_m["mae_kw"],
                "recursive_rmse_kw": rec_m["rmse_kw"],
                "direct_mae_kw": dir_m["mae_kw"],
                "direct_rmse_kw": dir_m["rmse_kw"],
                "seasonal_naive_24h_mae_kw": naive_m["mae_kw"],
                "seasonal_naive_24h_rmse_kw": naive_m["rmse_kw"],
            }
        )
    horizon_summary_df = pd.DataFrame(horizon_summary_rows).sort_values("horizon_step")
    horizon_summary_df.to_csv(metrics_dir / "multistep_backtest_summary.csv", index=False)

    # 6. Generate Diagnostic Figures
    _plot_evaluation_figures(
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
        test_eval_df=test_eval_df,
        hourly_summary=hourly_summary,
        horizon_summary_df=horizon_summary_df,
        primary_client=primary_client,
    )

    report_payload = {
        "primary_client": primary_client,
        "alpha": alpha,
        "target_coverage_pct": (1.0 - alpha) * 100.0,
        "split_conformal": {
            "radius_kw": round(sc_radius, 4),
            "val": sc_val_metrics.to_dict(),
            "test": sc_test_metrics.to_dict(),
        },
        "cqr_lgbm": {
            "q_hat_kw": round(q_cqr, 4),
            "val": cqr_val_metrics.to_dict(),
            "test": cqr_test_metrics.to_dict(),
        },
        "aci_online": {
            "gamma": 0.02,
            "window": 672,
            "final_alpha_t": round(float(aci_alphas[-1]), 4),
            "test": aci_test_metrics.to_dict(),
        },
        "multistep_backtest_origins": int(backtest_df["origin_ts"].nunique()),
        "multistep_summary": horizon_summary_df.to_dict(orient="records"),
    }
    eval_json = metrics_dir / "forecast_evaluation_report.json"
    eval_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    logger.info("Saved full forecast evaluation & uncertainty report to %s", eval_json)
    return report_payload


def _plot_evaluation_figures(
    metrics_dir: Path,
    figures_dir: Path,
    test_eval_df: pd.DataFrame,
    hourly_summary: pd.DataFrame,
    horizon_summary_df: pd.DataFrame,
    primary_client: str,
) -> None:
    """Save forecast comparison, CQR band, horizon degradation, and hourly uncertainty charts."""
    # Fig 07: Model comparison bar chart (reads training summary if available)
    train_summary_path = metrics_dir / "forecast_training_summary.json"
    if train_summary_path.exists():
        ts_data = json.loads(train_summary_path.read_text(encoding="utf-8"))
        test_comp = ts_data.get("test_comparison", {})
        if test_comp:
            names = list(test_comp.keys())
            maes = [test_comp[n]["mae_kw"] for n in names]
            rmses = [test_comp[n]["rmse_kw"] for n in names]
            x = np.arange(len(names))
            width = 0.38
            fig, ax = plt.subplots(figsize=(11, 5))
            ax.bar(x - width / 2, maes, width, label="Test MAE (kW)", color="#1f77b4")
            ax.bar(x + width / 2, rmses, width, label="Test RMSE (kW)", color="#ff7f0e")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=25, ha="right")
            ax.set_ylabel("Error (kW)")
            ax.set_title(f"{primary_client}: 4-Family 1-Step Forecasting Comparison (Held-Out Test)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures_dir / "07_model_comparison_bar.png", dpi=150)
            plt.close(fig)

    # Fig 08: Actual vs Predicted + 90% CQR band (7-day test window = 672 steps)
    sample = test_eval_df.iloc[: min(672, len(test_eval_df))]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(
        sample["timestamp"],
        sample["cqr_lo_kw"],
        sample["cqr_hi_kw"],
        color="#aec7e8",
        alpha=0.5,
        label="CQR 90% Prediction Interval",
    )
    ax.plot(sample["timestamp"], sample["actual_kw"], color="#111111", linewidth=1.2, label="Observed (kW)")
    ax.plot(sample["timestamp"], sample["pred_kw"], color="#d62728", linewidth=1.0, linestyle="--", label="Point Forecast (kW)")
    ax.set_title(f"{primary_client}: Held-Out Test Forecast & Heteroscedastic CQR 90% Interval (7 Days)")
    ax.set_ylabel("Consumption (kW)")
    ax.set_xlabel("Timestamp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "08_actual_vs_predicted_and_cqr.png", dpi=150)
    plt.close(fig)

    # Fig 09: Recursive vs Direct vs Seasonal-Naive by Horizon
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        horizon_summary_df["horizon_minutes"],
        horizon_summary_df["recursive_mae_kw"],
        marker="o",
        label="Recursive LightGBM MAE",
    )
    ax.plot(
        horizon_summary_df["horizon_minutes"],
        horizon_summary_df["direct_mae_kw"],
        marker="s",
        label="Direct LightGBM MAE",
    )
    ax.plot(
        horizon_summary_df["horizon_minutes"],
        horizon_summary_df["seasonal_naive_24h_mae_kw"],
        marker="^",
        linestyle="--",
        label="Seasonal-Naive (24h) MAE",
    )
    ax.set_title(f"{primary_client}: Multi-Step Forecast Error vs. Horizon (24 Test Origins)")
    ax.set_xlabel("Forecast Horizon (Minutes Ahead)")
    ax.set_ylabel("Mean Absolute Error (kW)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "09_recursive_vs_direct_horizon_error.png", dpi=150)
    plt.close(fig)

    # Fig 10: Hourly CQR vs Split Conformal Width & Empirical Coverage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(hourly_summary["hour"], hourly_summary["sc_width_kw"], marker="o", label="Split Conformal Width")
    ax1.plot(hourly_summary["hour"], hourly_summary["cqr_width_kw"], marker="s", label="CQR Width (Heteroscedastic)")
    ax1.set_title("Average 90% Interval Width by Hour of Day")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Interval Width (kW)")
    ax1.set_xticks(range(0, 24, 2))
    ax1.legend()

    ax2.plot(hourly_summary["hour"], hourly_summary["sc_coverage_pct"], marker="o", label="Split Conformal Coverage")
    ax2.plot(hourly_summary["hour"], hourly_summary["cqr_coverage_pct"], marker="s", label="CQR Coverage")
    ax2.axhline(90.0, color="red", linestyle="--", label="Target 90%")
    ax2.set_title("Empirical Coverage by Hour of Day")
    ax2.set_xlabel("Hour of Day")
    ax2.set_ylabel("Coverage (%)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_ylim(50, 102)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "10_cqr_hourly_width_and_coverage.png", dpi=150)
    plt.close(fig)
