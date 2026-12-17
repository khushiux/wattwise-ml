"""Safe model artifact loading and one-step / recursive / direct forecasting inference."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from wattwise.data.features import (
    DEFAULT_LAGS,
    DEFAULT_ROLLING_WINDOWS,
    add_calendar_features,
)
from wattwise.forecasting.train import (
    PANEL_CONSUMPTION_COLS,
    SCALE_ANCHOR_FLOOR,
    ModelArtifactMetadata,
)

logger = logging.getLogger("wattwise.forecasting.predict")


class ModelLoadError(RuntimeError):
    """Raised when a serialized model artifact fails validation or schema checks."""


def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_artifact(
    artifact_path: Path,
    verify_checksum: bool = True,
) -> tuple[Any, ModelArtifactMetadata]:
    """Validate metadata & SHA-256 integrity before loading a serialized model."""
    artifact_path = artifact_path.resolve()
    if not artifact_path.exists():
        raise ModelLoadError(
            f"Model artifact not found at {artifact_path}. "
            "Run `python scripts/train_forecaster.py` first."
        )

    meta_path = artifact_path.with_name(f"{artifact_path.stem}_metadata.json")
    if not meta_path.exists():
        raise ModelLoadError(
            f"Missing companion metadata file {meta_path}; refusing to load unverified model."
        )

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata = ModelArtifactMetadata(**raw_meta)

    if verify_checksum:
        actual_hash = _compute_sha256(artifact_path)
        if actual_hash != metadata.artifact_sha256:
            raise ModelLoadError(
                f"Checksum mismatch for {artifact_path.name}: expected {metadata.artifact_sha256}, "
                f"got {actual_hash}."
            )

    model_obj = joblib.load(artifact_path)
    return model_obj, metadata


def _validate_feature_schema(feature_df: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    """Ensure inference DataFrame contains exact expected features in training order."""
    missing = [col for col in expected_cols if col not in feature_df.columns]
    if missing:
        raise ValueError(f"Inference features missing required columns: {missing}")
    return feature_df[expected_cols]


def predict_one_step(
    model_obj: Any,
    metadata: ModelArtifactMetadata,
    feature_df: pd.DataFrame,
) -> np.ndarray:
    """Generate one-step-ahead point forecasts (kW) using known historical features."""
    X = _validate_feature_schema(feature_df, metadata.feature_names)
    preds = np.asarray(model_obj.predict(X), dtype=np.float64)
    return np.clip(preds, 0.0, None)


def predict_panel_model(
    model_obj: Any,
    metadata: ModelArtifactMetadata,
    norm_feature_df: pd.DataFrame,
    scale_col: str = "scale_anchor_kw",
) -> np.ndarray:
    """Predict normalized ratio via Global Panel model and rescale back to kW."""
    if scale_col not in norm_feature_df.columns:
        raise KeyError(f"Panel inference requires '{scale_col}' column.")
    X = _validate_feature_schema(norm_feature_df, metadata.feature_names)
    ratio_pred = np.asarray(model_obj.predict(X), dtype=np.float64)
    kw_pred = ratio_pred * norm_feature_df[scale_col].to_numpy(dtype=np.float64)
    return np.clip(kw_pred, 0.0, None)


def predict_direct_horizon(
    model_obj: Any,
    metadata: ModelArtifactMetadata,
    origin_feature_row: pd.DataFrame,
    target_timestamp: pd.Timestamp,
) -> float:
    """Predict a single future target timestamp directly from an origin feature row."""
    if len(origin_feature_row) != 1:
        raise ValueError("origin_feature_row must contain exactly one row.")
    row = origin_feature_row.copy()
    cal = add_calendar_features(
        pd.DataFrame({"timestamp": [pd.Timestamp(target_timestamp)]}),
        timestamp_col="timestamp",
    )
    for col in (
        "hour",
        "minute",
        "dayofweek",
        "day",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "is_dst_transition_day",
    ):
        row[col] = cal[col].to_numpy()
    X = _validate_feature_schema(row, metadata.feature_names)
    pred = float(model_obj.predict(X)[0])
    return max(0.0, pred)


def predict_recursive_horizon(
    model_obj: Any,
    metadata: ModelArtifactMetadata,
    history_series: pd.Series,
    horizon_steps: int = 96,
    freq: str = "15min",
    is_panel_ratio_model: bool = False,
) -> pd.DataFrame:
    """Generate genuine multi-step recursive forecasts beyond the last observed timestamp.

    Each predicted step ``y_hat_{t+k}`` is fed back into the rolling history buffer
    to construct lagged and rolling features for ``t+k+1``.
    """
    if horizon_steps < 1:
        raise ValueError("horizon_steps must be >= 1.")
    clean_hist = history_series.dropna().sort_index()
    min_required = max(max(DEFAULT_LAGS), max(DEFAULT_ROLLING_WINDOWS))
    if len(clean_hist) < min_required:
        raise ValueError(
            f"Recursive forecasting requires at least {min_required} historical points; "
            f"got {len(clean_hist)}."
        )

    buffer = clean_hist.iloc[-min_required:].to_numpy(dtype=np.float64).tolist()
    last_ts = pd.Timestamp(clean_hist.index[-1])
    step_delta = pd.Timedelta(freq)

    future_timestamps = [last_ts + step_delta * (k + 1) for k in range(horizon_steps)]
    cal_df = add_calendar_features(pd.DataFrame({"timestamp": future_timestamps}))

    forecasts: list[float] = []
    for step_idx, target_ts in enumerate(future_timestamps):
        arr = np.asarray(buffer, dtype=np.float64)
        row_dict: dict[str, float] = {
            col: float(cal_df.iloc[step_idx][col])
            for col in (
                "hour",
                "minute",
                "dayofweek",
                "day",
                "month",
                "is_weekend",
                "hour_sin",
                "hour_cos",
                "dow_sin",
                "dow_cos",
                "doy_sin",
                "doy_cos",
                "is_dst_transition_day",
            )
        }

        for lag in DEFAULT_LAGS:
            row_dict[f"lag_{lag}"] = float(arr[-lag])

        for win in DEFAULT_ROLLING_WINDOWS:
            window_slice = arr[-win:]
            row_dict[f"roll_mean_{win}"] = float(np.mean(window_slice))
            row_dict[f"roll_std_{win}"] = float(np.std(window_slice, ddof=1))
            if win == 96:
                row_dict["roll_min_96"] = float(np.min(window_slice))
                row_dict["roll_max_96"] = float(np.max(window_slice))

        # Approximate EWMA over available tail buffer cleanly
        ewm_val = float(pd.Series(arr[-96:]).ewm(span=16, adjust=False).mean().iloc[-1])
        row_dict["ewm_mean_16"] = ewm_val
        row_dict["diff_lag1_lag2"] = row_dict["lag_1"] - row_dict["lag_2"]
        row_dict["diff_lag1_lag96"] = row_dict["lag_1"] - row_dict["lag_96"]
        row_dict["diff_lag1_lag672"] = row_dict["lag_1"] - row_dict["lag_672"]

        if is_panel_ratio_model:
            scale = max(row_dict["roll_mean_672"], SCALE_ANCHOR_FLOOR)
            for col in PANEL_CONSUMPTION_COLS:
                if col in row_dict:
                    row_dict[col] = row_dict[col] / scale
            row_dict["log_scale_anchor"] = float(np.log1p(scale))
            if hasattr(model_obj, "booster_"):
                row_arr = np.array([[row_dict[c] for c in metadata.feature_names]], dtype=np.float64)
                raw_pred = float(model_obj.booster_.predict(row_arr)[0])
            else:
                row_df = pd.DataFrame([row_dict])
                X = _validate_feature_schema(row_df, metadata.feature_names)
                raw_pred = float(model_obj.predict(X)[0])
            yhat_kw = max(0.0, raw_pred * scale)
        else:
            if hasattr(model_obj, "booster_"):
                row_arr = np.array([[row_dict[c] for c in metadata.feature_names]], dtype=np.float64)
                raw_pred = float(model_obj.booster_.predict(row_arr)[0])
            else:
                row_df = pd.DataFrame([row_dict])
                X = _validate_feature_schema(row_df, metadata.feature_names)
                raw_pred = float(model_obj.predict(X)[0])
            yhat_kw = max(0.0, raw_pred)

        forecasts.append(yhat_kw)
        buffer.append(yhat_kw)

    return pd.DataFrame(
        {
            "timestamp": future_timestamps,
            "horizon_step": np.arange(1, horizon_steps + 1, dtype=int),
            "predicted_kw": forecasts,
            "forecast_mode": "recursive_multistep",
            "forecast_origin": last_ts,
        }
    )
