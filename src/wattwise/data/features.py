"""Leakage-safe temporal, cyclical, lag, rolling, and EWMA feature engineering.

All autoregressive features (lags, rolling statistics, EWMA, and recent deltas)
are strictly shifted by >= 1 step backward within each ``client_id`` group so
target values at time ``t`` or any future time ``> t`` never enter features for ``t``.
"""

from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

logger = logging.getLogger("wattwise.data.features")

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 4, 8, 96, 192, 672)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (4, 96, 672)


def _last_sunday_of_month(year: int, month: int) -> date:
    """Return the last Sunday of a given month (used for EU/Portugal DST transitions)."""
    next_month = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(1)
    offset = (next_month.dayofweek + 1) % 7
    return (next_month - pd.Timedelta(days=offset)).date()


def _eu_dst_transition_dates(years: list[int]) -> set[date]:
    """Compute March/October European DST transition dates for the given years."""
    dates: set[date] = set()
    for yr in years:
        dates.add(_last_sunday_of_month(yr, 3))
        dates.add(_last_sunday_of_month(yr, 10))
    return dates


def add_calendar_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Add deterministic calendar, cyclical sin/cos, and EU DST context features."""
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])

    hour = ts.dt.hour
    minute = ts.dt.minute
    tod_hours = hour + minute / 60.0
    dayofweek = ts.dt.dayofweek
    dayofyear = ts.dt.dayofyear

    out["hour"] = hour.astype("int16")
    out["minute"] = minute.astype("int16")
    out["dayofweek"] = dayofweek.astype("int16")
    out["day"] = ts.dt.day.astype("int16")
    out["month"] = ts.dt.month.astype("int16")
    out["is_weekend"] = (dayofweek >= 5).astype("int8")

    # Cyclical encodings preserve continuity across midnight and week boundaries
    out["hour_sin"] = np.sin(2.0 * np.pi * tod_hours / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * tod_hours / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dayofweek / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dayofweek / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * dayofyear / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * dayofyear / 365.25)

    years = sorted(ts.dt.year.unique().tolist())
    dst_dates = _eu_dst_transition_dates(years)
    out["is_dst_transition_day"] = ts.dt.date.isin(dst_dates).astype("int8")
    return out


def build_forecasting_features(
    df: pd.DataFrame,
    target_col: str = "consumption_kw",
    timestamp_col: str = "timestamp",
    group_col: str = "client_id",
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    ewm_span: int = 16,
    drop_na_rows: bool = True,
) -> pd.DataFrame:
    """Create leakage-safe features grouped strictly by client_id.

    Every lagged, rolling, and EWMA feature for timestamp ``t`` uses only
    observations at timestamps ``<= t - 1``.
    """
    required = {timestamp_col, target_col, group_col}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns for feature engineering: {sorted(missing_cols)}")
    if any(lag < 1 for lag in lags):
        raise ValueError("All lags must be >= 1 to prevent current-target leakage.")
    if any(w < 2 for w in rolling_windows):
        raise ValueError("All rolling windows must be >= 2.")

    work = df.sort_values([group_col, timestamp_col], kind="mergesort").reset_index(drop=True)
    work = add_calendar_features(work, timestamp_col=timestamp_col)

    grouped = work.groupby(group_col, sort=False)[target_col]

    # 1. Strictly past lags
    for lag in lags:
        work[f"lag_{lag}"] = grouped.shift(lag)

    # 2. Strictly past values shifted by 1 before rolling windows
    shifted_series = grouped.shift(1)
    work["_shifted_past"] = shifted_series
    shifted_grouped = work.groupby(group_col, sort=False)["_shifted_past"]

    for win in rolling_windows:
        work[f"roll_mean_{win}"] = shifted_grouped.transform(
            lambda s, w=win: s.rolling(window=w, min_periods=w).mean()
        )
        work[f"roll_std_{win}"] = shifted_grouped.transform(
            lambda s, w=win: s.rolling(window=w, min_periods=w).std()
        )
        if win == 96:
            work[f"roll_min_{win}"] = shifted_grouped.transform(
                lambda s, w=win: s.rolling(window=w, min_periods=w).min()
            )
            work[f"roll_max_{win}"] = shifted_grouped.transform(
                lambda s, w=win: s.rolling(window=w, min_periods=w).max()
            )

    # 3. Shifted EWMA (uses only t-1, t-2, ...)
    work[f"ewm_mean_{ewm_span}"] = shifted_grouped.transform(
        lambda s: s.ewm(span=ewm_span, adjust=False, min_periods=1).mean()
    )

    # 4. Recent momentum / deltas computed strictly from lagged features
    if "lag_1" in work.columns and "lag_2" in work.columns:
        work["diff_lag1_lag2"] = work["lag_1"] - work["lag_2"]
    if "lag_1" in work.columns and "lag_96" in work.columns:
        work["diff_lag1_lag96"] = work["lag_1"] - work["lag_96"]
    if "lag_1" in work.columns and "lag_672" in work.columns:
        work["diff_lag1_lag672"] = work["lag_1"] - work["lag_672"]

    work = work.drop(columns=["_shifted_past"])

    if drop_na_rows:
        before = len(work)
        feature_cols = get_feature_columns(work, target_col=target_col)
        work = work.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
        logger.debug("Dropped %d warm-up/missing feature rows (remaining: %d).", before - len(work), len(work))

    return work


def get_feature_columns(
    feature_df: pd.DataFrame,
    target_col: str = "consumption_kw",
    include_client_scale: bool = False,
) -> list[str]:
    """Return ordered list of numeric/categorical model feature names."""
    excluded = {
        "timestamp",
        "client_id",
        target_col,
        "is_missing_raw",
        "target",
    }
    if not include_client_scale:
        excluded.update({"train_mean_kw", "train_std_kw", "train_median_kw", "train_iqr_kw"})

    return [
        col
        for col in feature_df.columns
        if col not in excluded and not col.startswith("target_h")
    ]
