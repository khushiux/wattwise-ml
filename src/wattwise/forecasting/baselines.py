"""Simple, transparent forecasting baselines for electricity load benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaselineSpec:
    """Documentation record describing when a forecasting baseline is valid."""

    name: str
    lag_column: str
    max_direct_horizon_steps: int
    validity_note: str


PERSISTENCE_SPEC = BaselineSpec(
    name="persistence",
    lag_column="lag_1",
    max_direct_horizon_steps=1,
    validity_note=(
        "Valid for 1-step-ahead (15-min) forecasts when y_{t-1} is observed; "
        "beyond 1 step it repeats the last known observation flatly."
    ),
)

SEASONAL_NAIVE_24H_SPEC = BaselineSpec(
    name="seasonal_naive_24h",
    lag_column="lag_96",
    max_direct_horizon_steps=96,
    validity_note=(
        "Valid up to 24h (96 steps) without recursive feedback because y_{t-96} "
        "was observed at the same time on the previous day."
    ),
)

SEASONAL_NAIVE_7D_SPEC = BaselineSpec(
    name="seasonal_naive_7d",
    lag_column="lag_672",
    max_direct_horizon_steps=672,
    validity_note=(
        "Valid up to 7 days (672 steps) without recursive feedback because y_{t-672} "
        "was observed at the same time and weekday one week earlier."
    ),
)


def predict_persistence(feature_df: pd.DataFrame, lag_col: str = "lag_1") -> np.ndarray:
    """Predict the most recent observed consumption value (y_hat_t = y_{t-1})."""
    if lag_col not in feature_df.columns:
        raise KeyError(f"Persistence baseline requires column '{lag_col}'.")
    return feature_df[lag_col].to_numpy(dtype=np.float64)


def predict_seasonal_naive(feature_df: pd.DataFrame, lag_col: str = "lag_96") -> np.ndarray:
    """Predict using the corresponding seasonal lag (e.g., lag_96 = 24h, lag_672 = 7d)."""
    if lag_col not in feature_df.columns:
        raise KeyError(f"Seasonal-naive baseline requires column '{lag_col}'.")
    return feature_df[lag_col].to_numpy(dtype=np.float64)


def evaluate_persistence_and_seasonal_naive(
    feature_df: pd.DataFrame,
    target_col: str = "consumption_kw",
) -> dict[str, np.ndarray]:
    """Generate baseline predictions for all available naive methods on a feature table."""
    preds: dict[str, np.ndarray] = {}
    if "lag_1" in feature_df.columns:
        preds["persistence"] = predict_persistence(feature_df, "lag_1")
    if "lag_96" in feature_df.columns:
        preds["seasonal_naive_24h"] = predict_seasonal_naive(feature_df, "lag_96")
    if "lag_672" in feature_df.columns:
        preds["seasonal_naive_7d"] = predict_seasonal_naive(feature_df, "lag_672")
    if not preds:
        raise ValueError("No baseline lag columns (lag_1, lag_96, lag_672) found in feature_df.")
    if target_col not in feature_df.columns:
        raise KeyError(f"Target column '{target_col}' not found.")
    return preds
