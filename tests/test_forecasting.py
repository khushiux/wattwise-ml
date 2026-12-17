"""Unit and pipeline tests for baselines, 4-family training, artifact validation, and rollout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wattwise.forecasting.baselines import evaluate_persistence_and_seasonal_naive
from wattwise.forecasting.predict import (
    ModelLoadError,
    load_model_artifact,
    predict_direct_horizon,
    predict_one_step,
    predict_recursive_horizon,
)
from wattwise.forecasting.train import (
    compute_regression_metrics,
    train_all_forecasters,
)


def _make_synthetic_panel(n_clients: int = 8, periods: int = 1200) -> pd.DataFrame:
    """Create a synthetic multi-client seasonal panel for forecasting pipeline tests."""
    rng = np.random.default_rng(123)
    idx = pd.date_range("2013-01-01", periods=periods, freq="15min")
    hours = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    dow = idx.dayofweek.to_numpy()
    frames = []
    for c_idx in range(n_clients):
        scale = 15.0 * (c_idx + 1)
        signal = (
            scale
            + 0.4 * scale * np.sin(2.0 * np.pi * hours / 24.0)
            - 0.15 * scale * (dow >= 5)
            + rng.normal(0.0, 0.05 * scale, size=periods)
        )
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": idx,
                    "client_id": f"MT_{c_idx + 1:03d}",
                    "consumption_kw": np.clip(signal, 0.5, None),
                    "is_missing_raw": np.zeros(periods, dtype="int8"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_baselines_and_metrics_compute_cleanly() -> None:
    """Verify Persistence and Seasonal-Naive baseline shapes and metrics."""
    df = pd.DataFrame(
        {
            "consumption_kw": [10.0, 20.0, 30.0],
            "lag_1": [9.0, 18.0, 27.0],
            "lag_96": [12.0, 19.0, 28.0],
            "lag_672": [11.0, 21.0, 29.0],
        }
    )
    preds = evaluate_persistence_and_seasonal_naive(df)
    assert set(preds.keys()) == {"persistence", "seasonal_naive_24h", "seasonal_naive_7d"}
    metrics = compute_regression_metrics(
        df["consumption_kw"].to_numpy(),
        preds["persistence"],
        preds["seasonal_naive_24h"],
    )
    assert metrics["mae_kw"] == pytest.approx(2.0)
    assert metrics["mase_24h"] > 0.0


def test_train_all_forecasters_artifact_verification_and_rollout(tmp_path: Path) -> None:
    """Verify end-to-end 4-family training, checksum validation, and recursive/direct inference."""
    panel = _make_synthetic_panel(n_clients=8, periods=1200)
    models_dir = tmp_path / "models"

    summary = train_all_forecasters(
        panel_df=panel,
        models_dir=models_dir,
        primary_client="MT_001",
        dataset_sha256="synthetic_test_sha",
        random_seed=42,
        direct_horizons=(1, 4),
    )

    assert "local_ridge" in summary["validation_comparison"]
    assert "local_lightgbm" in summary["validation_comparison"]
    assert "local_xgboost" in summary["validation_comparison"]
    assert "local_ridge_lgbm_hybrid" in summary["validation_comparison"]
    assert "global_panel_lightgbm" in summary["validation_comparison"]
    assert len(summary["panel_unseen_clients_test"]) >= 1

    lgbm_path = Path(summary["saved_artifacts"]["local_lightgbm"])
    model_obj, metadata = load_model_artifact(lgbm_path)
    assert metadata.target_units == "kW"
    assert metadata.horizon_steps == 1

    # Verify recursive multi-step rollout produces expected columns & length
    client_series = (
        panel[panel["client_id"] == "MT_001"]
        .set_index("timestamp")["consumption_kw"]
        .sort_index()
    )
    rollout = predict_recursive_horizon(model_obj, metadata, client_series, horizon_steps=8)
    assert len(rollout) == 8
    assert (rollout["forecast_mode"] == "recursive_multistep").all()
    assert (rollout["predicted_kw"] >= 0.0).all()

    # Verify direct horizon prediction
    direct_path = Path(summary["saved_artifacts"]["direct_lightgbm_h4"])
    d_model, d_meta = load_model_artifact(direct_path)
    from wattwise.data.features import build_forecasting_features

    feat_one = build_forecasting_features(
        panel[panel["client_id"] == "MT_001"], drop_na_rows=True
    ).iloc[[-1]]
    one_step_pred = predict_one_step(model_obj, metadata, feat_one)
    assert one_step_pred.shape == (1,)
    direct_pred = predict_direct_horizon(
        d_model, d_meta, feat_one, pd.Timestamp(feat_one["timestamp"].iloc[0]) + pd.Timedelta("45min")
    )
    assert direct_pred >= 0.0

    # Verify tampered model file fails SHA-256 verification
    lgbm_path.write_bytes(b"corrupted_bytes")
    with pytest.raises(ModelLoadError, match="Checksum mismatch"):
        load_model_artifact(lgbm_path)

    # Verify insufficient history raises useful error
    with pytest.raises(ValueError, match="at least"):
        predict_recursive_horizon(model_obj, metadata, client_series.iloc[:20], horizon_steps=4)
