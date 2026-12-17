"""Unit tests for context-aware Residual MAD, Isolation Forest, and synthetic benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wattwise.anomaly.evaluation import (
    evaluate_binary_detections,
    inject_synthetic_anomalies,
    run_anomaly_benchmark_and_save,
)
from wattwise.anomaly.isolation_forest import ContextIsolationForestDetector
from wattwise.anomaly.residual_detector import ContextResidualMADDetector


def test_context_residual_mad_flags_unexpected_night_spike() -> None:
    """Verify contextual MAD catches an unusual residual without false-alarming normal hours."""
    rng = np.random.default_rng(10)
    idx = pd.date_range("2013-01-01", periods=1000, freq="15min")
    expected = 50.0 + 30.0 * np.sin(2.0 * np.pi * idx.hour.to_numpy() / 24.0)
    val_obs = expected + rng.normal(0.0, 2.0, size=1000)

    detector = ContextResidualMADDetector(z_threshold=3.5).fit(idx, val_obs, expected)

    test_idx = pd.date_range("2013-02-01", periods=20, freq="15min")
    test_exp = np.full(20, 40.0)
    test_obs = np.full(20, 40.0)
    test_obs[10] = 95.0  # large +55 kW unexpected surge

    scored = detector.score(test_idx, test_obs, test_exp)
    assert bool(scored.loc[10, "is_anomaly"]) is True
    assert scored.loc[10, "robust_z_score"] > 3.5
    assert scored["is_anomaly"].sum() == 1


def test_isolation_forest_detects_flatline_and_synthetic_benchmark() -> None:
    """Verify multivariate Isolation Forest catches frozen flatlines & benchmark runs cleanly."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2013-01-01", periods=600, freq="15min")
    expected = 100.0 + 20.0 * np.sin(2.0 * np.pi * idx.hour.to_numpy() / 24.0)
    clean_obs = expected + rng.normal(0.0, 4.0, size=600)

    if_det = ContextIsolationForestDetector(contamination=0.02, random_seed=42).fit(
        idx, clean_obs, expected
    )
    synth = inject_synthetic_anomalies(idx, clean_obs, seed=42)
    assert synth["is_injected_anomaly"].sum() > 20
    assert set(["spike", "drop", "persistent_shift", "flatline"]).issubset(
        set(synth["scenario_type"].unique())
    )

    scored = if_det.score(
        synth["timestamp"],
        synth["injected_observed_kw"].to_numpy(),
        expected,
    )
    metrics = evaluate_binary_detections(
        synth["is_injected_anomaly"].to_numpy(),
        scored["is_anomaly"].to_numpy(),
        synth["scenario_type"].to_numpy(),
        "isolation_forest",
    )
    assert metrics.recall > 0.2
    assert metrics.false_positive_rate < 0.1


def test_run_anomaly_benchmark_and_save_end_to_end(tmp_path) -> None:
    """Verify full anomaly training, saving, synthetic benchmark, and plotting pipeline."""
    rng = np.random.default_rng(7)
    n = 500
    val_idx = pd.date_range("2013-01-01", periods=n, freq="15min")
    test_idx = pd.date_range("2013-02-01", periods=n, freq="15min")
    val_exp = np.full(n, 80.0)
    test_exp = np.full(n, 80.0)

    val_df = pd.DataFrame({"timestamp": val_idx, "consumption_kw": val_exp + rng.normal(0, 2.0, n)})
    test_df = pd.DataFrame({"timestamp": test_idx, "consumption_kw": test_exp + rng.normal(0, 2.0, n)})

    report = run_anomaly_benchmark_and_save(
        val_df=val_df,
        val_expected_kw=val_exp,
        test_df=test_df,
        test_expected_kw=test_exp,
        models_dir=tmp_path / "models",
        figures_dir=tmp_path / "figures",
        metrics_dir=tmp_path / "metrics",
        primary_client="MT_TEST",
    )
    assert (tmp_path / "models" / "anomaly_residual_mad_MT_TEST.joblib").exists()
    assert (tmp_path / "models" / "anomaly_iforest_MT_TEST.joblib").exists()
    assert (tmp_path / "metrics" / "anomaly_evaluation_report.json").exists()
    assert (tmp_path / "figures" / "11_anomaly_detection_benchmark.png").exists()
    assert report["synthetic_benchmark"]["residual_mad"]["f1_score"] > 0.5
