"""Validation-calibrated forecast uncertainty: Split Conformal, CQR, and ACI."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from wattwise.forecasting.train import save_model_artifact

logger = logging.getLogger("wattwise.forecasting.uncertainty")


@dataclass(frozen=True)
class IntervalMetrics:
    """Empirical evaluation metrics for prediction intervals."""

    method: str
    target_coverage_pct: float
    empirical_coverage_pct: float
    coverage_gap_pct: float
    average_width_kw: float
    median_width_kw: float
    winkler_score: float

    def to_dict(self) -> dict[str, float | str]:
        """Serialize metrics to dictionary."""
        return asdict(self)


def compute_finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute finite-sample conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Calibration scores array must be non-empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1.")
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(arr, q_level, method="higher" if hasattr(np, "quantile") else "linear"))


def evaluate_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
    method: str = "conformal",
) -> IntervalMetrics:
    """Evaluate empirical coverage, interval width, and Winkler score on held-out data."""
    y_t = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)

    if not (len(y_t) == len(lo) == len(hi)) or len(y_t) == 0:
        raise ValueError("y_true, lower, and upper must be non-empty arrays of equal length.")

    covered = (y_t >= lo) & (y_t <= hi)
    width = np.maximum(0.0, hi - lo)
    miss_below = np.maximum(0.0, lo - y_t)
    miss_above = np.maximum(0.0, y_t - hi)
    winkler = width + (2.0 / alpha) * (miss_below + miss_above)

    emp_cov = float(np.mean(covered) * 100.0)
    target_cov = (1.0 - alpha) * 100.0

    return IntervalMetrics(
        method=method,
        target_coverage_pct=round(target_cov, 2),
        empirical_coverage_pct=round(emp_cov, 2),
        coverage_gap_pct=round(emp_cov - target_cov, 2),
        average_width_kw=round(float(np.mean(width)), 4),
        median_width_kw=round(float(np.median(width)), 4),
        winkler_score=round(float(np.mean(winkler)), 4),
    )


def fit_split_conformal_radius(
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Calibrate symmetric split-conformal radius strictly on validation residuals."""
    abs_res = np.abs(np.asarray(y_val, dtype=np.float64) - np.asarray(y_val_pred, dtype=np.float64))
    return compute_finite_sample_quantile(abs_res, alpha=alpha)


def apply_split_conformal(
    y_pred: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct constant-width non-negative prediction intervals around point forecasts."""
    preds = np.asarray(y_pred, dtype=np.float64)
    lower = np.clip(preds - radius, 0.0, None)
    upper = np.maximum(lower, preds + radius)
    return lower, upper


def fit_cqr_quantile_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    alpha: float = 0.10,
    seed: int = 42,
) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor, float]:
    """Fit LightGBM quantile models on training data and calibrate CQR on validation data.

    Uses the final 10% chronological slice of ``X_train`` for early stopping so
    the entire ``X_val`` split remains strictly untouched for conformal calibration.
    """
    n_tr = len(X_train)
    if n_tr < 50:
        raise ValueError("Need at least 50 training rows to fit CQR quantile models.")

    es_cutoff = max(20, int(n_tr * 0.90))
    X_tr_fit, y_tr_fit = X_train.iloc[:es_cutoff], y_train[:es_cutoff]
    X_tr_es, y_tr_es = X_train.iloc[es_cutoff:], y_train[es_cutoff:]

    common_params: dict[str, Any] = {
        "objective": "quantile",
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }

    q_low = lgb.LGBMRegressor(alpha=alpha / 2.0, **common_params)
    q_low.fit(
        X_tr_fit,
        y_tr_fit,
        eval_set=[(X_tr_es, y_tr_es)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    q_high = lgb.LGBMRegressor(alpha=1.0 - alpha / 2.0, **common_params)
    q_high.fit(
        X_tr_fit,
        y_tr_fit,
        eval_set=[(X_tr_es, y_tr_es)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    val_lo = q_low.predict(X_val)
    val_hi = q_high.predict(X_val)
    # Ensure raw quantile crossing does not invert scores
    raw_lo = np.minimum(val_lo, val_hi)
    raw_hi = np.maximum(val_lo, val_hi)

    conformity_scores = np.maximum(raw_lo - y_val, y_val - raw_hi)
    q_cqr = compute_finite_sample_quantile(conformity_scores, alpha=alpha)
    return q_low, q_high, q_cqr


def apply_cqr_intervals(
    q_low_model: lgb.LGBMRegressor,
    q_high_model: lgb.LGBMRegressor,
    X: pd.DataFrame,
    q_cqr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict heteroscedastic CQR intervals with conformal calibration adjustment."""
    pred_lo = np.asarray(q_low_model.predict(X), dtype=np.float64)
    pred_hi = np.asarray(q_high_model.predict(X), dtype=np.float64)
    raw_lo = np.minimum(pred_lo, pred_hi)
    raw_hi = np.maximum(pred_lo, pred_hi)

    lower = np.clip(raw_lo - q_cqr, 0.0, None)
    upper = np.maximum(lower, raw_hi + q_cqr)
    return lower, upper


def apply_adaptive_conformal_inference(
    y_stream: np.ndarray,
    y_pred_stream: np.ndarray,
    init_abs_residuals: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.02,
    window: int = 672,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Adaptive Conformal Inference (ACI) over an ordered sequential stream.

    At each step ``t``, predicts intervals using the current trailing residual
    window quantile at level ``1 - alpha_t``, then updates ``alpha_{t+1}`` based
    on whether ``y_t`` fell outside the interval.
    """
    y_true = np.asarray(y_stream, dtype=np.float64)
    y_pred = np.asarray(y_pred_stream, dtype=np.float64)
    history_res = list(np.asarray(init_abs_residuals, dtype=np.float64)[-window:])
    if not history_res:
        raise ValueError("init_abs_residuals must be non-empty.")

    alpha_t = float(alpha)
    lowers = np.zeros_like(y_true)
    uppers = np.zeros_like(y_true)
    alphas = np.zeros_like(y_true)

    for i in range(len(y_true)):
        alphas[i] = alpha_t
        q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
        radius = float(np.quantile(history_res[-window:], q_level))
        lo = max(0.0, float(y_pred[i] - radius))
        hi = max(lo, float(y_pred[i] + radius))
        lowers[i] = lo
        uppers[i] = hi

        err_t = 1.0 if (y_true[i] < lo or y_true[i] > hi) else 0.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.50))
        history_res.append(abs(float(y_true[i] - y_pred[i])))

    return lowers, uppers, alphas


def save_cqr_artifacts(
    q_low_model: lgb.LGBMRegressor,
    q_high_model: lgb.LGBMRegressor,
    q_cqr: float,
    split_conformal_radius: float,
    alpha: float,
    models_dir: Path,
    primary_client: str,
    dataset_sha256: str,
    train_period: str,
    val_period: str,
    feature_names: list[str],
    random_seed: int,
    val_cqr_metrics: IntervalMetrics,
) -> Path:
    """Persist CQR quantile models and calibration constants cleanly."""
    assumptions = (
        "Validation-calibrated CQR (5th/95th LightGBM quantiles + conformal shift). "
        "Temporal dependence across consecutive 15-min steps may affect finite-sample exchangeability."
    )
    save_model_artifact(
        model_obj=q_low_model,
        models_dir=models_dir,
        model_name=f"cqr_lgbm_lower_{primary_client}",
        model_type="LGBMQuantileRegressor",
        dataset_sha256=dataset_sha256,
        client_scope=primary_client,
        train_period=train_period,
        val_period=val_period,
        feature_names=feature_names,
        target_definition=f"Lower quantile ({alpha / 2:.3f}) consumption (kW)",
        horizon_steps=1,
        hyperparameters={"objective": "quantile", "alpha": alpha / 2.0},
        random_seed=random_seed,
        validation_metrics={"coverage_pct": val_cqr_metrics.empirical_coverage_pct},
        preprocessing_assumptions=assumptions,
    )
    save_model_artifact(
        model_obj=q_high_model,
        models_dir=models_dir,
        model_name=f"cqr_lgbm_upper_{primary_client}",
        model_type="LGBMQuantileRegressor",
        dataset_sha256=dataset_sha256,
        client_scope=primary_client,
        train_period=train_period,
        val_period=val_period,
        feature_names=feature_names,
        target_definition=f"Upper quantile ({1.0 - alpha / 2:.3f}) consumption (kW)",
        horizon_steps=1,
        hyperparameters={"objective": "quantile", "alpha": 1.0 - alpha / 2.0},
        random_seed=random_seed,
        validation_metrics={"coverage_pct": val_cqr_metrics.empirical_coverage_pct},
        preprocessing_assumptions=assumptions,
    )

    cal_path = models_dir / f"uncertainty_calibration_{primary_client}.json"
    cal_payload = {
        "client_id": primary_client,
        "alpha": alpha,
        "target_coverage_pct": (1.0 - alpha) * 100.0,
        "cqr_q_hat_kw": round(q_cqr, 6),
        "split_conformal_radius_kw": round(split_conformal_radius, 6),
        "validation_cqr_metrics": val_cqr_metrics.to_dict(),
    }
    cal_path.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    logger.info("Saved CQR calibration constants to %s", cal_path)
    return cal_path
