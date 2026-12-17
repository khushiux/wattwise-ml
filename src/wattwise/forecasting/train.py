"""Training pipelines for WattWise ML 4-family forecasting suite.

Model families trained and persisted with full schema & provenance metadata:
1. Naive baselines (Persistence, Seasonal-Naive 24h & 7d) - benchmarked without fitting.
2. Linear ML: Scaled Ridge Regression (captures linear trend/extrapolation).
3. Local Tree Ensembles: LightGBM, XGBoost, and Ridge+LightGBM Residual Hybrid.
4. Direct Multi-Horizon LightGBM models (15m, 1h, 6h, 12h, 24h ahead from origin).
5. Global Multi-Client Panel LightGBM (causal scale-normalized across observed cohort).
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wattwise.data.features import (
    DEFAULT_LAGS,
    DEFAULT_ROLLING_WINDOWS,
    add_calendar_features,
    build_forecasting_features,
    get_feature_columns,
)
from wattwise.data.preprocessing import split_chronological
from wattwise.forecasting.baselines import evaluate_persistence_and_seasonal_naive

logger = logging.getLogger("wattwise.forecasting.train")

DIRECT_HORIZON_STEPS: tuple[int, ...] = (1, 4, 24, 48, 96)
SCALE_ANCHOR_FLOOR = 0.1
PANEL_CONSUMPTION_COLS: tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_96",
    "lag_192",
    "lag_672",
    "roll_mean_4",
    "roll_std_4",
    "roll_mean_96",
    "roll_std_96",
    "roll_min_96",
    "roll_max_96",
    "roll_mean_672",
    "ewm_mean_16",
    "diff_lag1_lag2",
    "diff_lag1_lag96",
    "diff_lag1_lag672",
)


@dataclass(frozen=True)
class ModelArtifactMetadata:
    """Provenance, schema, and validation metrics stored alongside every model artifact."""

    model_name: str
    model_type: str
    trained_at_utc: str
    dataset_sha256: str
    client_scope: str
    train_period: str
    val_period: str
    feature_names: list[str]
    target_definition: str
    target_units: str
    horizon_steps: int
    hyperparameters: dict[str, Any]
    random_seed: int
    validation_metrics: dict[str, float]
    library_versions: dict[str, str]
    preprocessing_assumptions: str
    artifact_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to JSON-compatible dict."""
        return asdict(self)


class RidgeLGBMHybrid:
    """Two-stage hybrid: Ridge captures linear trend; LightGBM boosts residuals."""

    def __init__(self, ridge_pipeline: Pipeline, residual_lgbm: lgb.LGBMRegressor) -> None:
        self.ridge_pipeline = ridge_pipeline
        self.residual_lgbm = residual_lgbm

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict linear component + boosted non-linear residual."""
        linear_pred = self.ridge_pipeline.predict(X)
        residual_pred = self.residual_lgbm.predict(X)
        return linear_pred + residual_pred


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive_24h: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, wMAPE (ratio over mean), nRMSE (over mean), and optional MASE."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    err = y_t - y_p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mean_abs_y = float(np.mean(np.abs(y_t)))
    denom = mean_abs_y if mean_abs_y > 1e-9 else 1.0
    wmape_pct = float(100.0 * mae / denom)
    nrmse_pct = float(100.0 * rmse / denom)

    metrics: dict[str, float] = {
        "mae_kw": round(mae, 4),
        "rmse_kw": round(rmse, 4),
        "wmape_pct": round(wmape_pct, 4),
        "nrmse_pct": round(nrmse_pct, 4),
    }
    if y_naive_24h is not None:
        naive_mae = float(np.mean(np.abs(y_t - np.asarray(y_naive_24h, dtype=np.float64))))
        metrics["mase_24h"] = round(mae / naive_mae, 4) if naive_mae > 1e-9 else float("nan")
    return metrics


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a saved artifact file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _library_versions() -> dict[str, str]:
    """Record runtime Python and ML library versions for reproducibility."""
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "xgboost": xgb.__version__,
    }


def save_model_artifact(
    model_obj: Any,
    models_dir: Path,
    model_name: str,
    model_type: str,
    dataset_sha256: str,
    client_scope: str,
    train_period: str,
    val_period: str,
    feature_names: list[str],
    target_definition: str,
    horizon_steps: int,
    hyperparameters: dict[str, Any],
    random_seed: int,
    validation_metrics: dict[str, float],
    preprocessing_assumptions: str,
) -> tuple[Path, Path]:
    """Serialize a trained model bundle and its verified metadata JSON."""
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / f"{model_name}.joblib"
    meta_path = models_dir / f"{model_name}_metadata.json"

    joblib.dump(model_obj, artifact_path, compress=3)
    artifact_hash = _file_sha256(artifact_path)

    metadata = ModelArtifactMetadata(
        model_name=model_name,
        model_type=model_type,
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset_sha256=dataset_sha256,
        client_scope=client_scope,
        train_period=train_period,
        val_period=val_period,
        feature_names=list(feature_names),
        target_definition=target_definition,
        target_units="kW",
        horizon_steps=horizon_steps,
        hyperparameters=hyperparameters,
        random_seed=random_seed,
        validation_metrics=validation_metrics,
        library_versions=_library_versions(),
        preprocessing_assumptions=preprocessing_assumptions,
        artifact_sha256=artifact_hash,
    )
    meta_path.write_text(json.dumps(metadata.to_dict(), indent=2), encoding="utf-8")
    logger.info("Saved artifact %s (val MAE=%.4f)", artifact_path.name, validation_metrics.get("mae_kw", float("nan")))
    return artifact_path, meta_path


def _fit_ridge(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    alpha: float = 10.0,
) -> Pipeline:
    """Fit a standardized Ridge regression model."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def _fit_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int,
    params: dict[str, Any] | None = None,
) -> lgb.LGBMRegressor:
    """Fit a LightGBM regressor with validation early stopping."""
    default_params: dict[str, Any] = {
        "n_estimators": 800,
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
    if params:
        default_params.update(params)

    model = lgb.LGBMRegressor(**default_params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def _fit_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int,
) -> xgb.XGBRegressor:
    """Fit an XGBoost regressor with validation early stopping."""
    model = xgb.XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        early_stopping_rounds=40,
        eval_metric="rmse",
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def build_direct_horizon_dataset(
    base_feature_df: pd.DataFrame,
    horizon_step: int,
    target_col: str = "consumption_kw",
) -> tuple[pd.DataFrame, list[str]]:
    """Construct leakage-free direct multi-horizon training rows for horizon ``h``.

    At origin ``t``, historical lags stay anchored at ``<= t - 1``, while the
    target is ``y_{t + h - 1}`` and deterministic calendar features are aligned
    to the target timestamp ``t + h - 1``.
    """
    if horizon_step < 1:
        raise ValueError("horizon_step must be >= 1.")
    if horizon_step == 1:
        return base_feature_df.copy(), get_feature_columns(base_feature_df, target_col=target_col)

    shift_steps = horizon_step - 1
    work = base_feature_df.sort_values(["client_id", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )
    grouped = work.groupby("client_id", sort=False)

    target_ts = grouped["timestamp"].shift(-shift_steps)
    target_val = grouped[target_col].shift(-shift_steps)
    work = work.loc[target_val.notna() & target_ts.notna()].copy()
    work["target_horizon_kw"] = target_val.loc[work.index].astype("float64")
    work["target_timestamp"] = pd.to_datetime(target_ts.loc[work.index])

    # Replace origin calendar columns with deterministic future target-time calendar features
    cal_future = add_calendar_features(
        pd.DataFrame({"timestamp": work["target_timestamp"]}),
        timestamp_col="timestamp",
    )
    calendar_cols = [
        "hour",
        "minute",
        "dayofweek",
        "day",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "is_dst_transition_day",
    ]
    for col in calendar_cols:
        work[col] = cal_future[col].to_numpy()

    feature_cols = [
        col
        for col in get_feature_columns(work, target_col=target_col)
        if col != "target_timestamp" and col != "target_horizon_kw"
    ]
    return work.reset_index(drop=True), feature_cols


def prepare_causal_normalized_panel_features(
    feature_df: pd.DataFrame,
    target_col: str = "consumption_kw",
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize lags/rolling/target by strictly past ``roll_mean_672`` scale anchor.

    This enables Global Panel LightGBM to handle 4-order-of-magnitude client
    differences and generalize zero-shot to unseen clients without leakage.
    """
    work = feature_df.copy()
    scale = np.maximum(work["roll_mean_672"].to_numpy(dtype=np.float64), SCALE_ANCHOR_FLOOR)
    work["scale_anchor_kw"] = scale

    for col in PANEL_CONSUMPTION_COLS:
        if col in work.columns:
            work[col] = work[col].to_numpy(dtype=np.float64) / scale

    work["log_scale_anchor"] = np.log1p(scale)
    work["target_ratio"] = work[target_col].to_numpy(dtype=np.float64) / scale

    feature_cols = get_feature_columns(work, target_col=target_col)
    feature_cols = [c for c in feature_cols if c not in {"scale_anchor_kw", "target_ratio"}]
    return work, feature_cols


def train_all_forecasters(
    panel_df: pd.DataFrame,
    models_dir: Path,
    primary_client: str = "MT_309",
    dataset_sha256: str = "",
    random_seed: int = 42,
    direct_horizons: tuple[int, ...] = DIRECT_HORIZON_STEPS,
    unseen_clients: list[str] | None = None,
) -> dict[str, Any]:
    """Train the full 4-family forecasting suite and save verified artifacts.

    Returns a dictionary summarizing split boundaries, validation benchmarks,
    held-out test evaluation on the primary client, and saved artifact paths.
    """
    available_clients = sorted(panel_df["client_id"].astype(str).unique().tolist())
    if primary_client not in available_clients:
        raise ValueError(f"Primary client '{primary_client}' not found in panel_df.")

    # 1. Select unseen clients for Global Panel generalization check
    if unseen_clients is None:
        other_clients = [c for c in available_clients if c != primary_client]
        if len(other_clients) >= 6:
            # Pick 3 spread across list (panel cohort is diverse)
            pick_idx = [1, len(other_clients) // 2, len(other_clients) - 2]
            unseen_clients = [other_clients[i] for i in pick_idx]
        else:
            unseen_clients = []
    observed_clients = [c for c in available_clients if c not in set(unseen_clients)]

    logger.info(
        "Training 4-family suite: primary=%s | observed_panel=%d | unseen_holdout=%s",
        primary_client,
        len(observed_clients),
        unseen_clients,
    )

    # 2. Local Single-Client Suite (MT_309)
    local_raw = panel_df[panel_df["client_id"] == primary_client].copy()
    local_feat = build_forecasting_features(
        local_raw,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    local_split = split_chronological(local_feat, train_frac=0.70, val_frac=0.15)
    feature_cols = get_feature_columns(local_feat)

    X_train = local_split.train[feature_cols]
    y_train = local_split.train["consumption_kw"].to_numpy(dtype=np.float64)
    X_val = local_split.val[feature_cols]
    y_val = local_split.val["consumption_kw"].to_numpy(dtype=np.float64)
    X_test = local_split.test[feature_cols]
    y_test = local_split.test["consumption_kw"].to_numpy(dtype=np.float64)

    val_baselines = evaluate_persistence_and_seasonal_naive(local_split.val)
    test_baselines = evaluate_persistence_and_seasonal_naive(local_split.test)
    val_naive_24h = val_baselines["seasonal_naive_24h"]
    test_naive_24h = test_baselines["seasonal_naive_24h"]

    validation_table: dict[str, dict[str, float]] = {}
    test_table: dict[str, dict[str, float]] = {}

    for b_name, b_val_pred in val_baselines.items():
        validation_table[b_name] = compute_regression_metrics(y_val, b_val_pred, val_naive_24h)
        test_table[b_name] = compute_regression_metrics(y_test, test_baselines[b_name], test_naive_24h)

    train_period_str = f"{local_split.train_start} to {local_split.train_end}"
    val_period_str = f"{local_split.val_start} to {local_split.val_end}"
    assumptions = (
        "15-min UCI consumption (kW); leading pre-activation zeros trimmed; "
        "strictly shifted >=1-step lag/rolling features; chronological 70/15/15 split."
    )

    saved_artifacts: dict[str, str] = {}

    # 2a. Ridge Regression
    ridge_model = _fit_ridge(X_train, y_train, alpha=10.0)
    ridge_val_metrics = compute_regression_metrics(y_val, ridge_model.predict(X_val), val_naive_24h)
    validation_table["local_ridge"] = ridge_val_metrics
    test_table["local_ridge"] = compute_regression_metrics(
        y_test, ridge_model.predict(X_test), test_naive_24h
    )
    art_p, _ = save_model_artifact(
        model_obj=ridge_model,
        models_dir=models_dir,
        model_name=f"local_ridge_{primary_client}",
        model_type="RidgePipeline",
        dataset_sha256=dataset_sha256,
        client_scope=primary_client,
        train_period=train_period_str,
        val_period=val_period_str,
        feature_names=feature_cols,
        target_definition="1-step-ahead consumption (kW)",
        horizon_steps=1,
        hyperparameters={"alpha": 10.0},
        random_seed=random_seed,
        validation_metrics=ridge_val_metrics,
        preprocessing_assumptions=assumptions,
    )
    saved_artifacts["local_ridge"] = str(art_p)

    # 2b. Local LightGBM
    lgbm_model = _fit_lgbm(X_train, y_train, X_val, y_val, seed=random_seed)
    lgbm_val_metrics = compute_regression_metrics(y_val, lgbm_model.predict(X_val), val_naive_24h)
    validation_table["local_lightgbm"] = lgbm_val_metrics
    test_table["local_lightgbm"] = compute_regression_metrics(
        y_test, lgbm_model.predict(X_test), test_naive_24h
    )
    art_p, _ = save_model_artifact(
        model_obj=lgbm_model,
        models_dir=models_dir,
        model_name=f"local_lightgbm_{primary_client}",
        model_type="LGBMRegressor",
        dataset_sha256=dataset_sha256,
        client_scope=primary_client,
        train_period=train_period_str,
        val_period=val_period_str,
        feature_names=feature_cols,
        target_definition="1-step-ahead consumption (kW)",
        horizon_steps=1,
        hyperparameters=lgbm_model.get_params(),
        random_seed=random_seed,
        validation_metrics=lgbm_val_metrics,
        preprocessing_assumptions=assumptions,
    )
    saved_artifacts["local_lightgbm"] = str(art_p)

    # 2c. Local XGBoost
    xgb_model = _fit_xgboost(X_train, y_train, X_val, y_val, seed=random_seed)
    xgb_val_metrics = compute_regression_metrics(y_val, xgb_model.predict(X_val), val_naive_24h)
    validation_table["local_xgboost"] = xgb_val_metrics
    test_table["local_xgboost"] = compute_regression_metrics(
        y_test, xgb_model.predict(X_test), test_naive_24h
    )
    art_p, _ = save_model_artifact(
        model_obj=xgb_model,
        models_dir=models_dir,
        model_name=f"local_xgboost_{primary_client}",
        model_type="XGBRegressor",
        dataset_sha256=dataset_sha256,
        client_scope=primary_client,
        train_period=train_period_str,
        val_period=val_period_str,
        feature_names=feature_cols,
        target_definition="1-step-ahead consumption (kW)",
        horizon_steps=1,
        hyperparameters={"learning_rate": 0.05, "max_depth": 6, "min_child_weight": 10},
        random_seed=random_seed,
        validation_metrics=xgb_val_metrics,
        preprocessing_assumptions=assumptions,
    )
    saved_artifacts["local_xgboost"] = str(art_p)

    # 2d. Ridge + LightGBM Residual Hybrid
    train_res = y_train - ridge_model.predict(X_train)
    val_res = y_val - ridge_model.predict(X_val)
    res_lgbm = _fit_lgbm(X_train, train_res, X_val, val_res, seed=random_seed)
    hybrid_model = RidgeLGBMHybrid(ridge_pipeline=ridge_model, residual_lgbm=res_lgbm)
    hyb_val_metrics = compute_regression_metrics(y_val, hybrid_model.predict(X_val), val_naive_24h)
    validation_table["local_ridge_lgbm_hybrid"] = hyb_val_metrics
    test_table["local_ridge_lgbm_hybrid"] = compute_regression_metrics(
        y_test, hybrid_model.predict(X_test), test_naive_24h
    )
    art_p, _ = save_model_artifact(
        model_obj=hybrid_model,
        models_dir=models_dir,
        model_name=f"local_ridge_lgbm_hybrid_{primary_client}",
        model_type="RidgeLGBMHybrid",
        dataset_sha256=dataset_sha256,
        client_scope=primary_client,
        train_period=train_period_str,
        val_period=val_period_str,
        feature_names=feature_cols,
        target_definition="1-step-ahead consumption (kW)",
        horizon_steps=1,
        hyperparameters={"ridge_alpha": 10.0, "lgbm_learning_rate": 0.05},
        random_seed=random_seed,
        validation_metrics=hyb_val_metrics,
        preprocessing_assumptions=assumptions,
    )
    saved_artifacts["local_ridge_lgbm_hybrid"] = str(art_p)

    # 3. Direct Multi-Horizon LightGBM Models (15m, 1h, 6h, 12h, 24h)
    direct_horizon_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for h_step in direct_horizons:
        if h_step == 1:
            direct_horizon_metrics["h_1"] = {
                "val": lgbm_val_metrics,
                "test": test_table["local_lightgbm"],
            }
            continue
        h_df, h_cols = build_direct_horizon_dataset(local_feat, horizon_step=h_step)
        h_split = split_chronological(h_df, train_frac=0.70, val_frac=0.15)
        h_model = _fit_lgbm(
            h_split.train[h_cols],
            h_split.train["target_horizon_kw"].to_numpy(dtype=np.float64),
            h_split.val[h_cols],
            h_split.val["target_horizon_kw"].to_numpy(dtype=np.float64),
            seed=random_seed,
        )
        h_val_pred = h_model.predict(h_split.val[h_cols])
        h_test_pred = h_model.predict(h_split.test[h_cols])
        h_val_metrics = compute_regression_metrics(
            h_split.val["target_horizon_kw"].to_numpy(dtype=np.float64), h_val_pred
        )
        h_test_metrics = compute_regression_metrics(
            h_split.test["target_horizon_kw"].to_numpy(dtype=np.float64), h_test_pred
        )
        direct_horizon_metrics[f"h_{h_step}"] = {"val": h_val_metrics, "test": h_test_metrics}
        art_p, _ = save_model_artifact(
            model_obj=h_model,
            models_dir=models_dir,
            model_name=f"direct_lightgbm_{primary_client}_h{h_step}",
            model_type="LGBMRegressor",
            dataset_sha256=dataset_sha256,
            client_scope=primary_client,
            train_period=f"{h_split.train_start} to {h_split.train_end}",
            val_period=f"{h_split.val_start} to {h_split.val_end}",
            feature_names=h_cols,
            target_definition=f"Direct {h_step}-step-ahead ({h_step * 15} min) consumption (kW)",
            horizon_steps=h_step,
            hyperparameters=h_model.get_params(),
            random_seed=random_seed,
            validation_metrics=h_val_metrics,
            preprocessing_assumptions=assumptions,
        )
        saved_artifacts[f"direct_lightgbm_h{h_step}"] = str(art_p)

    # 4. Global Multi-Client Panel LightGBM (trained on observed cohort, causal normalized)
    obs_raw = panel_df[panel_df["client_id"].isin(observed_clients)].copy()
    obs_feat = build_forecasting_features(
        obs_raw,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    obs_norm, panel_cols = prepare_causal_normalized_panel_features(obs_feat)
    obs_split = split_chronological(obs_norm, train_frac=0.70, val_frac=0.15)

    panel_model = _fit_lgbm(
        obs_split.train[panel_cols],
        obs_split.train["target_ratio"].to_numpy(dtype=np.float64),
        obs_split.val[panel_cols],
        obs_split.val["target_ratio"].to_numpy(dtype=np.float64),
        seed=random_seed,
        params={"n_estimators": 600, "num_leaves": 63, "min_child_samples": 50},
    )

    # Evaluate Panel model on primary client validation & test (rescaled back to kW)
    primary_val_mask = obs_split.val["client_id"] == primary_client
    primary_test_mask = obs_split.test["client_id"] == primary_client
    p_val_kw = (
        panel_model.predict(obs_split.val.loc[primary_val_mask, panel_cols])
        * obs_split.val.loc[primary_val_mask, "scale_anchor_kw"].to_numpy()
    )
    p_test_kw = (
        panel_model.predict(obs_split.test.loc[primary_test_mask, panel_cols])
        * obs_split.test.loc[primary_test_mask, "scale_anchor_kw"].to_numpy()
    )
    p_val_true = obs_split.val.loc[primary_val_mask, "consumption_kw"].to_numpy()
    p_test_true = obs_split.test.loc[primary_test_mask, "consumption_kw"].to_numpy()

    panel_primary_val = compute_regression_metrics(
        p_val_true, p_val_kw, obs_split.val.loc[primary_val_mask, "lag_96"].to_numpy()
    )
    # Note: obs_norm scaled lag_96; compare MASE cleanly against raw val_naive_24h if lengths match
    if len(p_val_true) == len(y_val):
        panel_primary_val = compute_regression_metrics(p_val_true, p_val_kw, val_naive_24h)
        panel_primary_test = compute_regression_metrics(p_test_true, p_test_kw, test_naive_24h)
    else:
        panel_primary_test = compute_regression_metrics(p_test_true, p_test_kw)

    validation_table["global_panel_lightgbm"] = panel_primary_val
    test_table["global_panel_lightgbm"] = panel_primary_test

    # Evaluate Panel model across all observed cohort test rows + unseen holdout clients
    obs_test_kw = (
        panel_model.predict(obs_split.test[panel_cols])
        * obs_split.test["scale_anchor_kw"].to_numpy()
    )
    obs_test_metrics = compute_regression_metrics(
        obs_split.test["consumption_kw"].to_numpy(), obs_test_kw
    )

    unseen_metrics_by_client: dict[str, dict[str, float]] = {}
    if unseen_clients:
        unseen_raw = panel_df[panel_df["client_id"].isin(unseen_clients)].copy()
        unseen_feat = build_forecasting_features(
            unseen_raw,
            lags=DEFAULT_LAGS,
            rolling_windows=DEFAULT_ROLLING_WINDOWS,
            drop_na_rows=True,
        )
        unseen_norm, _ = prepare_causal_normalized_panel_features(unseen_feat)
        unseen_split = split_chronological(unseen_norm, train_frac=0.70, val_frac=0.15)
        for u_cid in unseen_clients:
            u_df = unseen_split.test[unseen_split.test["client_id"] == u_cid]
            u_pred_kw = panel_model.predict(u_df[panel_cols]) * u_df["scale_anchor_kw"].to_numpy()
            unseen_metrics_by_client[u_cid] = compute_regression_metrics(
                u_df["consumption_kw"].to_numpy(), u_pred_kw
            )

    art_p, _ = save_model_artifact(
        model_obj=panel_model,
        models_dir=models_dir,
        model_name="global_panel_lightgbm",
        model_type="LGBMRegressor",
        dataset_sha256=dataset_sha256,
        client_scope=f"panel_{len(observed_clients)}_observed_clients",
        train_period=f"{obs_split.train_start} to {obs_split.train_end}",
        val_period=f"{obs_split.val_start} to {obs_split.val_end}",
        feature_names=panel_cols,
        target_definition="1-step-ahead scale-normalized consumption ratio (y / max(roll_mean_672, 0.1))",
        horizon_steps=1,
        hyperparameters=panel_model.get_params(),
        random_seed=random_seed,
        validation_metrics=panel_primary_val,
        preprocessing_assumptions=(
            assumptions + " Causal scale normalization via shifted 7-day rolling mean."
        ),
    )
    saved_artifacts["global_panel_lightgbm"] = str(art_p)

    # Choose best 1-step model on primary client strictly by validation RMSE
    best_model_name = min(validation_table, key=lambda name: validation_table[name]["rmse_kw"])

    summary = {
        "primary_client": primary_client,
        "observed_clients": observed_clients,
        "unseen_clients": unseen_clients,
        "split_dates": {
            "train": f"{local_split.train_start} to {local_split.train_end}",
            "val": f"{local_split.val_start} to {local_split.val_end}",
            "test": f"{local_split.test_start} to {local_split.test_end}",
            "n_train": len(local_split.train),
            "n_val": len(local_split.val),
            "n_test": len(local_split.test),
        },
        "best_model_by_val_rmse": best_model_name,
        "validation_comparison": validation_table,
        "test_comparison": test_table,
        "direct_horizon_comparison": direct_horizon_metrics,
        "panel_observed_test_overall": obs_test_metrics,
        "panel_unseen_clients_test": unseen_metrics_by_client,
        "saved_artifacts": saved_artifacts,
    }
    return summary
