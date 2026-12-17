"""Unit tests for SHAP explanations (tree & linear) and anomaly alert narratives."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wattwise.explainability.anomaly_explanation import build_anomaly_alert_table
from wattwise.explainability.shap_explainer import (
    CAUSATION_DISCLAIMER,
    compute_global_shap_importance,
    compute_regime_shap_comparison,
    explain_single_prediction,
)


def test_shap_tree_explainer_additivity_and_regime_comparison() -> None:
    """Verify TreeExplainer global, local additivity, and peak/off-peak regime comparison."""
    rng = np.random.default_rng(42)
    hours = np.tile(np.arange(24), 10)
    lag_1 = 50.0 + 10.0 * np.sin(2.0 * np.pi * hours / 24.0) + rng.normal(0, 1.0, len(hours))
    X = pd.DataFrame({"hour": hours, "lag_1": lag_1, "is_weekend": (hours % 7 >= 5).astype(int)})
    y = 0.8 * lag_1 + 0.5 * hours + rng.normal(0, 0.5, len(hours))

    model = lgb.LGBMRegressor(n_estimators=40, random_state=42, verbose=-1).fit(X, y)

    imp_df, shap_vals, base_val = compute_global_shap_importance(model, X, top_n=3)
    assert list(imp_df.columns) == ["feature", "mean_abs_shap"]
    assert len(imp_df) == 3

    local = explain_single_prediction(model, X.iloc[[0]])
    all_shap_sum = float(shap_vals[0].sum())
    assert base_val + all_shap_sum == pytest.approx(local.predicted_value, abs=1e-2)
    assert local.disclaimer == CAUSATION_DISCLAIMER

    regime_df = compute_regime_shap_comparison(model, X, top_n=3)
    assert "peak_mean_abs_shap" in regime_df.columns
    assert "offpeak_mean_abs_shap" in regime_df.columns


def test_linear_pipeline_shap_fallback_works() -> None:
    """Verify RidgePipeline receives exact linear attribution without errors."""
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [4.0, 3.0, 2.0, 1.0]})
    y = np.array([2.0, 4.0, 6.0, 8.0])
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))]).fit(X, y)

    local = explain_single_prediction(pipe, X.iloc[[0]])
    assert len(local.contributions) == 2
    assert local.predicted_value == pytest.approx(float(pipe.predict(X.iloc[[0]])[0]), abs=1e-3)


def test_build_anomaly_alert_table_avoids_unsupported_fault_claims() -> None:
    """Verify anomaly explanation cards explain statistical deviations responsibly."""
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2014-06-01 03:00:00", "2014-06-01 03:15:00"]),
            "detector": ["residual_mad", "isolation_forest"],
            "observed_kw": [250.0, 100.0],
            "expected_kw": [110.0, 102.0],
            "residual_kw": [140.0, -2.0],
            "context_scale_kw": [15.0, 0.0],
            "rolling_std_1h": [5.0, 0.0],
            "anomaly_score": [9.3, 0.12],
            "threshold": [3.5, 0.0],
            "is_anomaly": [True, True],
        }
    )
    alerts = build_anomaly_alert_table(df)
    assert len(alerts) == 2
    for text in alerts["explanation"]:
        lower = text.lower()
        assert "theft" not in lower
        assert "requires investigation" in lower or "not a confirmed fault" in lower
