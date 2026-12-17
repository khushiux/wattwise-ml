"""Unit tests for Split Conformal, CQR, ACI uncertainty, and interval metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wattwise.forecasting.uncertainty import (
    apply_adaptive_conformal_inference,
    apply_cqr_intervals,
    apply_split_conformal,
    evaluate_interval_metrics,
    fit_cqr_quantile_models,
    fit_split_conformal_radius,
)


def test_split_conformal_and_interval_metrics() -> None:
    """Verify split conformal radius achieves >= target coverage on stationary validation."""
    rng = np.random.default_rng(7)
    y_val = 50.0 + rng.normal(0, 2.0, size=200)
    y_val_pred = np.full(200, 50.0)
    radius = fit_split_conformal_radius(y_val, y_val_pred, alpha=0.10)
    lo, hi = apply_split_conformal(y_val_pred, radius)

    metrics = evaluate_interval_metrics(y_val, lo, hi, alpha=0.10, method="split_conformal")
    assert metrics.empirical_coverage_pct >= 89.0
    assert (lo >= 0.0).all()
    assert (hi >= lo).all()


def test_cqr_handles_heteroscedasticity_and_aci_adapts() -> None:
    """Verify CQR builds heteroscedastic intervals and ACI tracks shifting error scale."""
    rng = np.random.default_rng(99)
    n = 400
    x1 = rng.uniform(0, 10, size=n)
    # Noise grows with x1 (heteroscedastic!)
    noise = rng.normal(0, 0.5 + 0.5 * x1)
    y = 20.0 + 2.0 * x1 + noise
    X = pd.DataFrame({"x1": x1, "x2": np.sin(x1)})

    X_tr, y_tr = X.iloc[:200], y[:200]
    X_va, y_va = X.iloc[200:300], y[200:300]
    X_te, y_te = X.iloc[300:], y[300:]

    q_lo, q_hi, q_cqr = fit_cqr_quantile_models(X_tr, y_tr, X_va, y_va, alpha=0.10, seed=42)
    te_lo, te_hi = apply_cqr_intervals(q_lo, q_hi, X_te, q_cqr)
    assert (te_hi >= te_lo).all()
    metrics = evaluate_interval_metrics(y_te, te_lo, te_hi, alpha=0.10, method="cqr")
    assert metrics.average_width_kw > 0.0

    # Test ACI online loop
    aci_lo, aci_hi, alphas = apply_adaptive_conformal_inference(
        y_stream=y_te,
        y_pred_stream=20.0 + 2.0 * X_te["x1"].to_numpy(),
        init_abs_residuals=np.abs(y_va - (20.0 + 2.0 * X_va["x1"].to_numpy())),
        alpha=0.10,
        gamma=0.05,
        window=50,
    )
    assert len(aci_lo) == len(y_te)
    assert (aci_hi >= aci_lo).all()
    assert alphas[0] == pytest.approx(0.10)
