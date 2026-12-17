"""Unit tests for preprocessing, duplicate/gap handling, and chronological splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wattwise.data.preprocessing import (
    fit_client_scale_stats,
    preprocess_panel,
    preprocess_single_client,
    split_chronological,
)


def test_preprocess_sorts_deduplicates_and_preserves_missing_vs_zero() -> None:
    """Verify out-of-order sorting, duplicate averaging, gap insertion, and zero preservation."""
    timestamps = pd.to_datetime(
        [
            "2013-01-01 00:30:00",
            "2013-01-01 00:00:00",  # out of order
            "2013-01-01 00:15:00",
            "2013-01-01 00:15:00",  # duplicate -> mean of 10 and 20 = 15
            "2013-01-01 01:00:00",  # 00:45 missing -> inserted NaN
        ]
    )
    series = pd.Series([0.0, 5.0, 10.0, 20.0, 30.0], index=timestamps)

    out, stats = preprocess_single_client(
        series,
        client_id="MT_TEST",
        duplicate_policy="mean",
        trim_leading_zeros=False,
        max_causal_ffill_steps=0,
    )

    assert stats.duplicates_removed == 1
    assert stats.reindexed_gaps_inserted == 1
    assert stats.raw_missing_count == 1
    assert out["timestamp"].is_monotonic_increasing
    assert out.loc[out["timestamp"] == pd.Timestamp("2013-01-01 00:15:00"), "consumption_kw"].iloc[0] == pytest.approx(15.0)
    # Genuine zero at 00:30 stays 0.0 and is NOT flagged as missing
    row_0030 = out.loc[out["timestamp"] == pd.Timestamp("2013-01-01 00:30:00")].iloc[0]
    assert row_0030["consumption_kw"] == pytest.approx(0.0)
    assert row_0030["is_missing_raw"] == 0
    # Missing timestamp at 00:45 stays NaN and IS flagged as missing
    row_0045 = out.loc[out["timestamp"] == pd.Timestamp("2013-01-01 00:45:00")].iloc[0]
    assert pd.isna(row_0045["consumption_kw"])
    assert row_0045["is_missing_raw"] == 1


def test_preprocess_never_backfills_leading_missing_values() -> None:
    """Verify causal forward-fill only looks backward and never pulls future values."""
    idx = pd.date_range("2013-01-01 00:00:00", periods=5, freq="15min")
    series = pd.Series([np.nan, 10.0, np.nan, np.nan, 40.0], index=idx)

    out, stats = preprocess_single_client(
        series,
        client_id="MT_FFILL",
        trim_leading_zeros=False,
        max_causal_ffill_steps=1,
    )
    assert pd.isna(out.iloc[0]["consumption_kw"])  # Cannot backfill from 00:15
    assert out.iloc[2]["consumption_kw"] == pytest.approx(10.0)  # Forward-filled 1 step
    assert pd.isna(out.iloc[3]["consumption_kw"])  # Exceeds limit=1, stays NaN
    assert stats.causal_ffill_count == 1
    assert stats.remaining_missing_count == 2


def test_trim_leading_zeros_preserves_mid_series_zeros() -> None:
    """Verify leading pre-activation zeros are trimmed while mid-series zeros remain."""
    idx = pd.date_range("2013-01-01", periods=6, freq="15min")
    series = pd.Series([0.0, 0.0, 12.0, 0.0, 15.0, 18.0], index=idx)

    out, stats = preprocess_single_client(series, client_id="MT_TRIM", trim_leading_zeros=True)
    assert stats.leading_zero_rows_trimmed == 2
    assert len(out) == 4
    assert out.iloc[0]["consumption_kw"] == pytest.approx(12.0)
    assert out.iloc[1]["consumption_kw"] == pytest.approx(0.0)


def test_preprocess_panel_and_chronological_split() -> None:
    """Verify multi-client panel preprocessing, split ratios, and train-only scale stats."""
    idx = pd.date_range("2013-01-01", periods=100, freq="15min")
    wide = pd.DataFrame(
        {
            "MT_A": np.linspace(10.0, 20.0, 100),
            "MT_B": np.linspace(100.0, 200.0, 100),
        },
        index=idx,
    )
    panel, _ = preprocess_panel(wide)
    split = split_chronological(panel, train_frac=0.70, val_frac=0.15)
    assert len(split.train) == 140
    assert len(split.val) == 30
    assert len(split.test) == 30

    scale_stats = fit_client_scale_stats(split.train)
    assert set(scale_stats["client_id"]) == {"MT_A", "MT_B"}
    mean_a = float(scale_stats.loc[scale_stats["client_id"] == "MT_A", "train_mean_kw"].iloc[0])
    assert 10.0 <= mean_a <= 17.5
