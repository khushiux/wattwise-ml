"""Unit tests for calendar, cyclical, lag, rolling, and EWMA feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wattwise.data.features import (
    add_calendar_features,
    build_forecasting_features,
    get_feature_columns,
)


def test_calendar_cyclical_continuity_across_midnight() -> None:
    """Verify cyclical hour encodings are bounded and continuous across midnight."""
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2013-06-01 23:45:00", "2013-06-02 00:00:00", "2013-06-02 12:00:00"]
            ),
            "client_id": ["MT_1", "MT_1", "MT_1"],
            "consumption_kw": [10.0, 11.0, 20.0],
        }
    )
    cal = add_calendar_features(df)
    assert cal["hour_sin"].between(-1.0, 1.0).all()
    assert cal["hour_cos"].between(-1.0, 1.0).all()
    # 23:45 and 00:00 are adjacent (cos close to +1), unlike 00:00 vs 12:00 (cos = -1)
    assert cal.iloc[0]["hour_cos"] > 0.99
    assert cal.iloc[1]["hour_cos"] == pytest.approx(1.0)
    assert cal.iloc[2]["hour_cos"] == pytest.approx(-1.0)
    assert cal.iloc[1]["is_weekend"] == 1  # 2013-06-02 is Sunday


def test_lag_and_shifted_rolling_values_are_exact() -> None:
    """Verify lags and shifted rolling statistics match manual hand calculations."""
    idx = pd.date_range("2013-01-01", periods=10, freq="15min")
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "client_id": "MT_1",
            "consumption_kw": [float(i * 10) for i in range(10)],  # 0, 10, 20, ..., 90
        }
    )
    feat = build_forecasting_features(
        df,
        lags=(1, 2),
        rolling_windows=(4,),
        ewm_span=2,
        drop_na_rows=True,
    )
    # First eligible row is index 4 (consumption = 40.0), with past values [0, 10, 20, 30]
    first = feat.iloc[0]
    assert first["consumption_kw"] == pytest.approx(40.0)
    assert first["lag_1"] == pytest.approx(30.0)
    assert first["lag_2"] == pytest.approx(20.0)
    assert first["roll_mean_4"] == pytest.approx(np.mean([0.0, 10.0, 20.0, 30.0]))
    assert first["roll_std_4"] == pytest.approx(np.std([0.0, 10.0, 20.0, 30.0], ddof=1))
    assert first["diff_lag1_lag2"] == pytest.approx(10.0)

    feature_cols = get_feature_columns(feat)
    assert "consumption_kw" not in feature_cols
    assert "timestamp" not in feature_cols
    assert "client_id" not in feature_cols


def test_rejects_zero_or_negative_lag() -> None:
    """Verify lag=0 (current target leakage) raises ValueError immediately."""
    idx = pd.date_range("2013-01-01", periods=10, freq="15min")
    df = pd.DataFrame({"timestamp": idx, "client_id": "MT_1", "consumption_kw": range(10)})
    with pytest.raises(ValueError, match="lags must be >= 1"):
        build_forecasting_features(df, lags=(0, 1), rolling_windows=(4,))
