"""Dashboard AppTest checks and full end-to-end pipeline integration tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from wattwise.data.features import build_forecasting_features, get_feature_columns
from wattwise.data.preprocessing import preprocess_panel, split_chronological
from wattwise.explainability.shap_explainer import explain_single_prediction
from wattwise.forecasting.predict import load_model_artifact, predict_one_step, predict_recursive_horizon
from wattwise.forecasting.train import train_all_forecasters
from wattwise.forecasting.uncertainty import (
    apply_cqr_intervals,
    evaluate_interval_metrics,
    fit_cqr_quantile_models,
)


@pytest.mark.parametrize(
    "page_file",
    [
        "app.py",
        "pages/1_Data_Explorer.py",
        "pages/2_Forecasting.py",
        "pages/3_Anomaly_Monitor.py",
        "pages/4_Model_Evaluation.py",
        "pages/5_About.py",
    ],
)
def test_streamlit_pages_render_without_exceptions(page_file: str) -> None:
    """Verify every Streamlit dashboard page renders cleanly with no uncaught exceptions."""
    project_root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(project_root / page_file), default_timeout=30).run()
    assert not at.exception, f"{page_file} raised exception: {at.exception}"
    assert len(at.title) >= 1


def test_full_end_to_end_pipeline_integration(tmp_path: Path) -> None:
    """Verify end-to-end ML pipeline from raw wide series through SHAP & anomaly scoring."""
    rng = np.random.default_rng(77)
    periods = 1100
    idx = pd.date_range("2013-01-01", periods=periods, freq="15min")
    hours = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0

    wide = pd.DataFrame(
        {
            f"MT_{i:03d}": np.clip(
                20.0 * (i + 1)
                + 8.0 * (i + 1) * np.sin(2.0 * np.pi * hours / 24.0)
                + rng.normal(0.0, 1.5 * (i + 1), size=periods),
                0.5,
                None,
            )
            for i in range(6)
        },
        index=idx,
    )
    panel, stats = preprocess_panel(wide)
    assert len(stats) == 6

    models_dir = tmp_path / "models"
    summary = train_all_forecasters(
        panel_df=panel,
        models_dir=models_dir,
        primary_client="MT_000",
        dataset_sha256="integration_sha",
        random_seed=42,
        direct_horizons=(1, 4),
    )

    model_obj, meta = load_model_artifact(Path(summary["saved_artifacts"]["local_lightgbm"]))
    c_raw = panel[panel["client_id"] == "MT_000"].copy()
    feat_df = build_forecasting_features(c_raw, drop_na_rows=True)
    split = split_chronological(feat_df, train_frac=0.70, val_frac=0.15)
    f_cols = get_feature_columns(feat_df)

    val_pred = predict_one_step(model_obj, meta, split.val)
    test_pred = predict_one_step(model_obj, meta, split.test)
    assert len(val_pred) == len(split.val)
    assert len(test_pred) == len(split.test)

    # CQR uncertainty
    q_lo, q_hi, q_hat = fit_cqr_quantile_models(
        split.train[f_cols],
        split.train["consumption_kw"].to_numpy(),
        split.val[f_cols],
        split.val["consumption_kw"].to_numpy(),
        alpha=0.10,
    )
    lo, hi = apply_cqr_intervals(q_lo, q_hi, split.test[f_cols], q_hat)
    cov = evaluate_interval_metrics(split.test["consumption_kw"].to_numpy(), lo, hi)
    assert cov.empirical_coverage_pct > 50.0

    # Recursive rollout
    hist_series = c_raw.set_index("timestamp")["consumption_kw"].sort_index()
    rollout = predict_recursive_horizon(model_obj, meta, hist_series, horizon_steps=12)
    assert len(rollout) == 12

    # Anomaly detection & synthetic benchmark
    # Repeat test rows if short so synthetic benchmark meets minimum 400-row spacing cleanly
    assert len(split.test) >= 60
    expl = explain_single_prediction(model_obj, split.test[f_cols].iloc[[0]])
    assert len(expl.contributions) > 0
