"""Multivariate context-aware Isolation Forest detector for structural anomalies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def build_isolation_forest_features(
    timestamps: pd.Series | pd.DatetimeIndex,
    observed_kw: np.ndarray,
    expected_kw: np.ndarray,
) -> pd.DataFrame:
    """Build multivariate context + volatility features for Isolation Forest.

    Includes ``rolling_std_1h`` (over the latest 4 15-min points ending at t) so
    frozen/flatline patterns stand out even when raw magnitude is ordinary.
    """
    ts_series = pd.Series(pd.to_datetime(timestamps))
    obs = pd.Series(np.asarray(observed_kw, dtype=np.float64))
    exp = pd.Series(np.asarray(expected_kw, dtype=np.float64))
    res = obs - exp

    hours = ts_series.dt.hour.to_numpy(dtype=float)
    minutes = ts_series.dt.minute.to_numpy(dtype=float)
    tod = hours + minutes / 60.0
    dow = ts_series.dt.dayofweek.to_numpy(dtype=float)

    rolling_std_1h = obs.rolling(window=4, min_periods=1).std().fillna(0.0)
    rolling_std_2h = obs.rolling(window=8, min_periods=1).std().fillna(0.0)
    step_delta = obs.diff().fillna(0.0)

    # Causal count of consecutive identical positive readings (captures frozen/flatlined series)
    is_flat_step = (step_delta.abs() <= 1e-6) & (obs > 0.0)
    streak = np.zeros(len(obs), dtype=np.float64)
    running = 0
    for i, flat in enumerate(is_flat_step.to_numpy()):
        running = running + 1 if flat else 0
        streak[i] = float(running)

    return pd.DataFrame(
        {
            "observed_kw": obs.to_numpy(dtype=np.float64),
            "residual_kw": res.to_numpy(dtype=np.float64),
            "abs_residual_kw": np.abs(res.to_numpy(dtype=np.float64)),
            "rolling_std_1h": rolling_std_1h.to_numpy(dtype=np.float64),
            "rolling_std_2h": rolling_std_2h.to_numpy(dtype=np.float64),
            "zero_change_streak": streak,
            "step_delta_15m": step_delta.to_numpy(dtype=np.float64),
            "hour_sin": np.sin(2.0 * np.pi * tod / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * tod / 24.0),
            "is_weekend": (dow >= 5).astype(np.float64),
        }
    )


@dataclass
class ContextIsolationForestDetector:
    """Unsupervised multivariate detector scoring structural/contextual unusualness.

    Note: Isolation Forest scores measure statistical unusualness relative to
    historical normal behavior — they do not establish theft or hardware faults.
    """

    contamination: float = 0.01
    n_estimators: int = 200
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < self.contamination < 0.5):
            raise ValueError("contamination must lie strictly between 0 and 0.5.")
        self.scaler_ = StandardScaler()
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_seed,
            n_jobs=-1,
        )
        self.feature_names_: list[str] = []
        self.threshold_: float = 0.0
        self.is_fitted_: bool = False

    def fit(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        observed_kw: np.ndarray,
        expected_kw: np.ndarray,
        calibration_quantile: float | None = None,
    ) -> "ContextIsolationForestDetector":
        """Fit scaler and Isolation Forest strictly on training/validation normal periods."""
        feat_df = build_isolation_forest_features(timestamps, observed_kw, expected_kw)
        self.feature_names_ = list(feat_df.columns)
        X_scaled = self.scaler_.fit_transform(feat_df)
        self.model_.fit(X_scaled)

        # Positive anomaly score = more unusual (-decision_function)
        train_scores = -self.model_.decision_function(X_scaled)
        if calibration_quantile is not None:
            self.threshold_ = float(np.quantile(train_scores, calibration_quantile))
        else:
            self.threshold_ = 0.0
        self.is_fitted_ = True
        return self

    def score(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        observed_kw: np.ndarray,
        expected_kw: np.ndarray,
    ) -> pd.DataFrame:
        """Score observations using positive unusualness score and threshold."""
        if not self.is_fitted_:
            raise RuntimeError("ContextIsolationForestDetector must be fitted before score().")

        ts_series = pd.Series(pd.to_datetime(timestamps))
        feat_df = build_isolation_forest_features(ts_series, observed_kw, expected_kw)
        X_scaled = self.scaler_.transform(feat_df[self.feature_names_])
        scores = -self.model_.decision_function(X_scaled)
        is_anomaly = scores >= self.threshold_

        return pd.DataFrame(
            {
                "timestamp": ts_series.to_numpy(),
                "observed_kw": np.asarray(observed_kw, dtype=np.float64),
                "expected_kw": np.asarray(expected_kw, dtype=np.float64),
                "residual_kw": feat_df["residual_kw"].to_numpy(dtype=np.float64),
                "rolling_std_1h": feat_df["rolling_std_1h"].to_numpy(dtype=np.float64),
                "anomaly_score": scores,
                "threshold": self.threshold_,
                "is_anomaly": is_anomaly,
                "detector": "isolation_forest",
            }
        )
