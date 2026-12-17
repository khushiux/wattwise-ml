"""Cached data, artifact, and evaluation metric loaders for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from wattwise.anomaly.isolation_forest import ContextIsolationForestDetector
from wattwise.anomaly.residual_detector import ContextResidualMADDetector
from wattwise.config import WattWiseConfig, load_config
from wattwise.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, build_forecasting_features
from wattwise.data.preprocessing import split_chronological
from wattwise.forecasting.predict import (
    load_model_artifact,
    predict_one_step,
    predict_panel_model,
)
from wattwise.forecasting.train import prepare_causal_normalized_panel_features
from wattwise.forecasting.uncertainty import apply_cqr_intervals, apply_split_conformal


@st.cache_resource
def get_config() -> WattWiseConfig:
    """Return cached WattWiseConfig."""
    cfg = load_config()
    cfg.ensure_directories()
    return cfg


def read_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Read a JSON file if present, returning None cleanly when absent."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_panel_cache_path(config: WattWiseConfig) -> tuple[Path | None, bool]:
    """Return (parquet_path, is_sample_subset), preferring full processed cohort."""
    full_cache = config.data_processed_dir / "panel_cohort.parquet"
    if full_cache.exists():
        return full_cache, False
    sample_cache = config.data_sample_dir / "demo_cohort.parquet"
    if sample_cache.exists():
        return sample_cache, True
    return None, False


@st.cache_data(show_spinner=False)
def load_cached_panel(parquet_path_str: str) -> pd.DataFrame | None:
    """Load preprocessed cohort Parquet cache once per session."""
    path = Path(parquet_path_str)
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_eda_client_table(csv_path_str: str) -> pd.DataFrame | None:
    """Load full 370-client EDA summary CSV if present."""
    path = Path(csv_path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


def get_available_clients(panel_df: pd.DataFrame | None) -> list[str]:
    """Return sorted list of client IDs available in the cached cohort."""
    if panel_df is None or panel_df.empty:
        return []
    return sorted(panel_df["client_id"].astype(str).unique().tolist())


@st.cache_data(show_spinner=False)
def get_client_series_df(parquet_path_str: str, client_id: str) -> pd.DataFrame:
    """Extract and sort a single client's preprocessed timeline from cached Parquet."""
    panel = load_cached_panel(parquet_path_str)
    if panel is None:
        return pd.DataFrame()
    sub = panel[panel["client_id"] == client_id].sort_values("timestamp").reset_index(drop=True)
    return sub


@st.cache_data(show_spinner=False)
def compute_client_backtest_view(
    parquet_path_str: str,
    models_dir_str: str,
    client_id: str,
    model_choice: str = "auto",
) -> dict[str, Any]:
    """Compute held-out test backtest predictions, uncertainty intervals, and split info.

    Uses local LightGBM + CQR when ``client_id == "MT_309"`` and local artifacts exist,
    or Global Panel LightGBM for any client in the cohort.
    """
    models_dir = Path(models_dir_str)
    client_df = get_client_series_df(parquet_path_str, client_id)
    if client_df.empty:
        raise ValueError(f"No data found for client '{client_id}'.")

    feat_df = build_forecasting_features(
        client_df,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    split = split_chronological(feat_df, train_frac=0.70, val_frac=0.15)

    local_path = models_dir / f"local_lightgbm_{client_id}.joblib"
    panel_path = models_dir / "global_panel_lightgbm.joblib"
    use_local = (model_choice == "local_lightgbm") or (
        model_choice == "auto" and local_path.exists()
    )

    if use_local and local_path.exists():
        model_obj, meta = load_model_artifact(local_path)
        val_pred = predict_one_step(model_obj, meta, split.val)
        test_pred = predict_one_step(model_obj, meta, split.test)
        is_panel_model = False
        eval_features_test = split.test[meta.feature_names]
    elif panel_path.exists():
        model_obj, meta = load_model_artifact(panel_path)
        norm_val, _ = prepare_causal_normalized_panel_features(split.val)
        norm_test, _ = prepare_causal_normalized_panel_features(split.test)
        val_pred = predict_panel_model(model_obj, meta, norm_val)
        test_pred = predict_panel_model(model_obj, meta, norm_test)
        is_panel_model = True
        eval_features_test = norm_test[meta.feature_names]
    else:
        raise FileNotFoundError(
            "No trained forecasting model found in `models/`. "
            "Run `python scripts/train_forecaster.py` first."
        )

    y_val = split.val["consumption_kw"].to_numpy(dtype=np.float64)
    y_test = split.test["consumption_kw"].to_numpy(dtype=np.float64)

    # Prediction intervals: use saved CQR if matching client & local model, else validation split conformal
    cqr_lo_path = models_dir / f"cqr_lgbm_lower_{client_id}.joblib"
    cqr_hi_path = models_dir / f"cqr_lgbm_upper_{client_id}.joblib"
    cal_path = models_dir / f"uncertainty_calibration_{client_id}.json"

    if not is_panel_model and cqr_lo_path.exists() and cqr_hi_path.exists() and cal_path.exists():
        q_lo_m, _ = load_model_artifact(cqr_lo_path)
        q_hi_m, _ = load_model_artifact(cqr_hi_path)
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        lo_kw, hi_kw = apply_cqr_intervals(
            q_lo_m, q_hi_m, split.test[meta.feature_names], float(cal_data["cqr_q_hat_kw"])
        )
        interval_method = "CQR (Heteroscedastic 90% PI)"
    else:
        abs_res = np.abs(y_val - val_pred)
        q_level = min(1.0, float(np.ceil((len(abs_res) + 1) * 0.90) / len(abs_res)))
        radius = float(np.quantile(abs_res, q_level))
        lo_kw, hi_kw = apply_split_conformal(test_pred, radius)
        interval_method = "Validation Split Conformal (90% PI)"

    backtest_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(split.test["timestamp"]),
            "observed_kw": y_test,
            "predicted_kw": test_pred,
            "lower_90_kw": lo_kw,
            "upper_90_kw": hi_kw,
            "residual_kw": y_test - test_pred,
        }
    )

    return {
        "client_id": client_id,
        "model_name": meta.model_name,
        "is_panel_model": is_panel_model,
        "interval_method": interval_method,
        "split": split,
        "val_pred": val_pred,
        "backtest_df": backtest_df,
        "eval_features_test": eval_features_test,
        "model_path": str(local_path if not is_panel_model else panel_path),
    }


@st.cache_data(show_spinner=False)
def run_client_anomaly_scoring(
    parquet_path_str: str,
    models_dir_str: str,
    client_id: str,
    z_threshold: float = 3.5,
    contamination: float = 0.01,
) -> dict[str, pd.DataFrame]:
    """Score held-out test window with validation-calibrated Residual MAD and Isolation Forest."""
    bt = compute_client_backtest_view(
        parquet_path_str=parquet_path_str,
        models_dir_str=models_dir_str,
        client_id=client_id,
        model_choice="auto",
    )
    split = bt["split"]
    val_pred = bt["val_pred"]
    test_pred = bt["backtest_df"]["predicted_kw"].to_numpy(dtype=np.float64)

    models_dir = Path(models_dir_str)
    mad_path = models_dir / f"anomaly_residual_mad_{client_id}.joblib"
    if_path = models_dir / f"anomaly_iforest_{client_id}.joblib"

    if mad_path.exists() and abs(z_threshold - 3.5) < 1e-6:
        mad_det = joblib.load(mad_path)
    else:
        mad_det = ContextResidualMADDetector(z_threshold=z_threshold).fit(
            split.val["timestamp"],
            split.val["consumption_kw"].to_numpy(dtype=np.float64),
            val_pred,
        )

    if if_path.exists() and abs(contamination - 0.01) < 1e-6:
        if_det = joblib.load(if_path)
    else:
        if_det = ContextIsolationForestDetector(
            contamination=contamination, random_seed=42
        ).fit(
            split.val["timestamp"],
            split.val["consumption_kw"].to_numpy(dtype=np.float64),
            val_pred,
        )

    mad_scores = mad_det.score(
        split.test["timestamp"],
        split.test["consumption_kw"].to_numpy(dtype=np.float64),
        test_pred,
    )
    if_scores = if_det.score(
        split.test["timestamp"],
        split.test["consumption_kw"].to_numpy(dtype=np.float64),
        test_pred,
    )
    return {"residual_mad": mad_scores, "isolation_forest": if_scores}
