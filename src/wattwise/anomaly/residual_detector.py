"""Context-aware residual anomaly detector using Hour x Day-Type Robust MAD Z-scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAD_CONSISTENCY_CONSTANT = 1.4826


@dataclass
class ContextResidualMADDetector:
    """Detect unusual residuals relative to (hour, is_weekend) normal baseline spread.

    Fits median and scaled MAD strictly on validation/training residuals so extreme
    outliers cannot inflate standard deviation and test labels are never touched.
    """

    z_threshold: float = 3.5
    min_scale_floor: float = 1e-3

    def __post_init__(self) -> None:
        if self.z_threshold <= 0:
            raise ValueError("z_threshold must be > 0.")
        self.context_medians_: dict[tuple[int, int], float] = {}
        self.context_scales_: dict[tuple[int, int], float] = {}
        self.global_median_: float = 0.0
        self.global_scale_: float = 1.0
        self.is_fitted_: bool = False

    def fit(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        observed_kw: np.ndarray,
        expected_kw: np.ndarray,
    ) -> "ContextResidualMADDetector":
        """Calibrate per-context median and robust MAD scale on clean validation residuals."""
        ts_series = pd.Series(pd.to_datetime(timestamps))
        residuals = np.asarray(observed_kw, dtype=np.float64) - np.asarray(
            expected_kw, dtype=np.float64
        )
        if len(residuals) == 0:
            raise ValueError("Cannot fit ContextResidualMADDetector on empty residuals.")

        global_med = float(np.median(residuals))
        global_mad = float(np.median(np.abs(residuals - global_med)) * MAD_CONSISTENCY_CONSTANT)
        self.global_median_ = global_med
        self.global_scale_ = max(global_mad, self.min_scale_floor)

        ctx_df = pd.DataFrame(
            {
                "hour": ts_series.dt.hour.to_numpy(dtype=int),
                "is_weekend": (ts_series.dt.dayofweek >= 5).to_numpy(dtype=int),
                "residual": residuals,
            }
        )

        self.context_medians_.clear()
        self.context_scales_.clear()
        floor = max(self.global_scale_ * 0.25, self.min_scale_floor)

        for (hr, wknd), grp in ctx_df.groupby(["hour", "is_weekend"]):
            vals = grp["residual"].to_numpy(dtype=np.float64)
            med = float(np.median(vals))
            mad_scaled = float(np.median(np.abs(vals - med)) * MAD_CONSISTENCY_CONSTANT)
            self.context_medians_[(int(hr), int(wknd))] = med
            self.context_scales_[(int(hr), int(wknd))] = max(mad_scaled, floor)

        self.is_fitted_ = True
        return self

    def score(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        observed_kw: np.ndarray,
        expected_kw: np.ndarray,
    ) -> pd.DataFrame:
        """Score observations and return contextual z-scores, flags, and explanations."""
        if not self.is_fitted_:
            raise RuntimeError("ContextResidualMADDetector must be fitted before calling score().")

        ts_series = pd.Series(pd.to_datetime(timestamps))
        obs = np.asarray(observed_kw, dtype=np.float64)
        exp = np.asarray(expected_kw, dtype=np.float64)
        residuals = obs - exp

        hours = ts_series.dt.hour.to_numpy(dtype=int)
        weekends = (ts_series.dt.dayofweek >= 5).to_numpy(dtype=int)

        robust_z = np.zeros(len(residuals), dtype=np.float64)
        baseline_scales = np.zeros(len(residuals), dtype=np.float64)
        for i, (hr, wknd, res) in enumerate(zip(hours, weekends, residuals)):
            key = (int(hr), int(wknd))
            med = self.context_medians_.get(key, self.global_median_)
            scale = self.context_scales_.get(key, self.global_scale_)
            baseline_scales[i] = scale
            robust_z[i] = (res - med) / scale

        abs_z = np.abs(robust_z)
        is_anomaly = abs_z >= self.z_threshold

        return pd.DataFrame(
            {
                "timestamp": ts_series.to_numpy(),
                "observed_kw": obs,
                "expected_kw": exp,
                "residual_kw": residuals,
                "context_scale_kw": baseline_scales,
                "robust_z_score": robust_z,
                "anomaly_score": abs_z,
                "threshold": self.z_threshold,
                "is_anomaly": is_anomaly,
                "detector": "residual_mad",
            }
        )
