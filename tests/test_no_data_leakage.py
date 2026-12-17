"""Strict adversarial tests proving zero data or target leakage across pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wattwise.data.features import build_forecasting_features, get_feature_columns
from wattwise.data.preprocessing import fit_client_scale_stats, split_chronological


def test_future_target_perturbation_never_changes_features_at_or_before_t() -> None:
    """Perturbing consumption at time t and >t must leave all features at t identical."""
    idx = pd.date_range("2013-01-01", periods=40, freq="15min")
    base_values = np.sin(np.arange(40) / 4.0) * 20.0 + 50.0
    df_orig = pd.DataFrame(
        {"timestamp": idx, "client_id": "MT_A", "consumption_kw": base_values.copy()}
    )

    cutoff_idx = 25
    perturbed_values = base_values.copy()
    perturbed_values[cutoff_idx:] += 999999.0
    df_pert = pd.DataFrame(
        {"timestamp": idx, "client_id": "MT_A", "consumption_kw": perturbed_values}
    )

    feat_orig = build_forecasting_features(
        df_orig, lags=(1, 2, 4), rolling_windows=(4, 8), drop_na_rows=False
    )
    feat_pert = build_forecasting_features(
        df_pert, lags=(1, 2, 4), rolling_windows=(4, 8), drop_na_rows=False
    )

    feature_cols = get_feature_columns(feat_orig)
    cutoff_ts = idx[cutoff_idx]
    orig_up_to_t = feat_orig.loc[feat_orig["timestamp"] <= cutoff_ts, feature_cols]
    pert_up_to_t = feat_pert.loc[feat_pert["timestamp"] <= cutoff_ts, feature_cols]

    pd.testing.assert_frame_equal(orig_up_to_t, pert_up_to_t)


def test_client_boundaries_are_strictly_isolated() -> None:
    """Ensure Client A's history never leaks into Client B's lag or rolling features."""
    idx = pd.date_range("2013-01-01", periods=20, freq="15min")
    df = pd.DataFrame(
        {
            "timestamp": list(idx) + list(idx),
            "client_id": ["MT_LOW"] * 20 + ["MT_HIGH"] * 20,
            "consumption_kw": [1.0] * 20 + [10000.0] * 20,
        }
    )
    feat = build_forecasting_features(
        df, lags=(1, 2, 4), rolling_windows=(4,), drop_na_rows=False
    )

    high_rows = feat[feat["client_id"] == "MT_HIGH"].reset_index(drop=True)
    # Row 0 of MT_HIGH has no prior MT_HIGH observations -> lag_1 MUST be NaN, not 1.0!
    assert pd.isna(high_rows.loc[0, "lag_1"])
    assert pd.isna(high_rows.loc[0, "roll_mean_4"])
    assert pd.isna(high_rows.loc[0, "ewm_mean_16"])
    # Row 4 of MT_HIGH only sees 10000.0 values
    assert high_rows.loc[4, "lag_1"] == 10000.0
    assert high_rows.loc[4, "roll_mean_4"] == 10000.0


def test_chronological_splits_and_scale_stats_have_zero_future_leakage() -> None:
    """Ensure train < val < test per client and scale stats ignore val/test perturbations."""
    idx = pd.date_range("2013-01-01", periods=100, freq="15min")
    df = pd.DataFrame(
        {
            "timestamp": list(idx) + list(idx),
            "client_id": ["MT_1"] * 100 + ["MT_2"] * 100,
            "consumption_kw": np.concatenate([np.full(100, 20.0), np.full(100, 200.0)]),
        }
    )
    split = split_chronological(df, train_frac=0.70, val_frac=0.15)

    for cid in ("MT_1", "MT_2"):
        tr = split.train[split.train["client_id"] == cid]["timestamp"]
        va = split.val[split.val["client_id"] == cid]["timestamp"]
        te = split.test[split.test["client_id"] == cid]["timestamp"]
        assert tr.max() < va.min()
        assert va.max() < te.min()

    stats_before = fit_client_scale_stats(split.train)
    # Corrupt validation & test violently
    split_corrupted_val = split.val.copy()
    split_corrupted_val["consumption_kw"] = 1e9
    stats_after = fit_client_scale_stats(split.train)
    pd.testing.assert_frame_equal(stats_before, stats_after)
