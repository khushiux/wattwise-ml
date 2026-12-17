"""Unit tests for EDA summary statistics and figure generation (synthetic fixtures)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wattwise.data.eda import (
    compute_client_summary_table,
    compute_lag_autocorrelations,
    run_eda_pipeline,
    select_representative_clients,
)


def _make_synthetic_eda_df(periods: int = 2000) -> pd.DataFrame:
    """Build a small synthetic 4-client 15-min DataFrame for EDA pipeline testing."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2013-01-01", periods=periods, freq="15min")
    hours = idx.hour.to_numpy()
    daily_wave = 20.0 + 10.0 * np.sin(2 * np.pi * hours / 24.0)

    mt_early = np.clip(daily_wave + rng.normal(0, 1.0, size=periods), 0.1, None)
    mt_high = np.clip(daily_wave * 20.0 + rng.normal(0, 10.0, size=periods), 1.0, None)
    mt_late = np.where(np.arange(periods) < periods // 2, 0.0, daily_wave * 2.0)
    mt_sparse = np.where(np.arange(periods) % 5 == 0, daily_wave, 0.0)

    df = pd.DataFrame(
        {
            "MT_EARLY": mt_early,
            "MT_HIGH": mt_high,
            "MT_LATE": mt_late,
            "MT_SPARSE": mt_sparse,
        },
        index=idx,
    )
    df.index.name = "timestamp"
    return df


def test_compute_client_summary_and_representative_selection() -> None:
    """Verify leading-zero detection, summary metrics, and representative picks."""
    df = _make_synthetic_eda_df()
    summary_df = compute_client_summary_table(df)
    assert len(summary_df) == 4
    late_row = summary_df.loc[summary_df["client_id"] == "MT_LATE"].iloc[0]
    assert late_row["leading_zero_rows"] == 1000

    rep = select_representative_clients(summary_df)
    assert set(rep.keys()) == {
        "full_history_median_scale",
        "high_scale",
        "late_starter",
        "high_active_zero_rate",
    }
    assert rep["high_scale"] == "MT_HIGH"


def test_compute_lag_autocorrelations_and_pipeline_outputs(tmp_path: Path) -> None:
    """Verify ACF computation and end-to-end EDA report + figure outputs."""
    df = _make_synthetic_eda_df(periods=1500)
    acf = compute_lag_autocorrelations(df["MT_EARLY"], lags=(1, 96))
    assert acf["lag_96"] > 0.7

    figures_dir = tmp_path / "figures"
    metrics_dir = tmp_path / "metrics"
    report_path = tmp_path / "eda_report.md"

    summary, _, saved_figs = run_eda_pipeline(
        df=df,
        figures_dir=figures_dir,
        metrics_dir=metrics_dir,
        report_path=report_path,
    )
    assert summary.n_clients == 4
    assert len(saved_figs) == 6
    assert all(p.exists() and p.stat().st_size > 0 for p in saved_figs)
    assert (metrics_dir / "eda_summary.json").exists()
    assert (metrics_dir / "client_eda_summary.csv").exists()
    assert report_path.exists()
