"""Optional FastAPI inference service for WattWise ML (Phase 12).

Exposes typed endpoints for health checks, recursive demand forecasting,
and context-aware anomaly scoring without coupling to the Streamlit UI.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from wattwise import __version__
from wattwise.anomaly.isolation_forest import ContextIsolationForestDetector
from wattwise.anomaly.residual_detector import ContextResidualMADDetector
from wattwise.config import WattWiseConfig, load_config
from wattwise.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, build_forecasting_features
from wattwise.data.preprocessing import split_chronological
from wattwise.explainability.anomaly_explanation import build_anomaly_alert_table
from wattwise.forecasting.predict import (
    ModelLoadError,
    load_model_artifact,
    predict_one_step,
    predict_panel_model,
    predict_recursive_horizon,
)
from wattwise.forecasting.train import prepare_causal_normalized_panel_features

app = FastAPI(
    title="WattWise ML API",
    version=__version__,
    description=(
        "Research & educational REST API for electricity demand forecasting "
        "and context-aware anomaly scoring."
    ),
)


class HealthResponse(BaseModel):
    """Typed health check response."""

    status: str
    version: str
    cached_clients_count: int
    model_artifacts_count: int


class ForecastRequest(BaseModel):
    """Typed forecast request payload."""

    client_id: str = Field(..., min_length=1, examples=["MT_309"])
    horizon_steps: int = Field(default=16, ge=1, le=96)
    model_choice: Literal["auto", "local_lightgbm", "global_panel_lightgbm"] = "auto"


class ForecastPoint(BaseModel):
    """Single forecasted 15-minute step."""

    timestamp: str
    horizon_step: int
    predicted_kw: float


class ForecastResponse(BaseModel):
    """Typed recursive multi-step forecast response."""

    client_id: str
    model_name: str
    forecast_mode: str
    forecast_origin: str
    units: str = "kW"
    predictions: list[ForecastPoint]


class AnomalyScoreRequest(BaseModel):
    """Typed anomaly scoring request payload."""

    client_id: str = Field(..., min_length=1, examples=["MT_309"])
    detector: Literal["residual_mad", "isolation_forest"] = "residual_mad"
    z_threshold: float = Field(default=3.5, gt=0.5, le=10.0)
    contamination: float = Field(default=0.01, gt=0.001, lt=0.5)
    limit: int = Field(default=25, ge=1, le=500)


class AnomalyAlertItem(BaseModel):
    """Single flagged anomaly alert."""

    timestamp: str
    observed_kw: float
    expected_kw: float
    residual_kw: float
    anomaly_score: float
    threshold: float
    explanation: str


class AnomalyScoreResponse(BaseModel):
    """Typed anomaly scoring summary and flagged alerts."""

    client_id: str
    detector: str
    scored_intervals: int
    flagged_count: int
    note: str
    alerts: list[AnomalyAlertItem]


def get_app_config() -> WattWiseConfig:
    """Return project configuration (overrideable in tests via dependency_overrides)."""
    return load_config()


@lru_cache(maxsize=2)
def _load_panel_cached(parquet_path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path_str)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _resolve_cache_file(cfg: WattWiseConfig):
    full_cache = cfg.data_processed_dir / "panel_cohort.parquet"
    if full_cache.exists():
        return full_cache
    sample_cache = cfg.data_sample_dir / "demo_cohort.parquet"
    if sample_cache.exists():
        return sample_cache
    return None


def _get_panel_df(cfg: WattWiseConfig) -> pd.DataFrame:
    cache_path = _resolve_cache_file(cfg)
    if cache_path is None:
        raise HTTPException(
            status_code=503,
            detail="Preprocessed cohort cache not found. Run `python scripts/prepare_data.py` first.",
        )
    return _load_panel_cached(str(cache_path))


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Report service status, cached client count, and available model artifacts."""
    cfg = get_app_config()
    cache_path = _resolve_cache_file(cfg)
    n_clients = 0
    if cache_path is not None:
        panel = _load_panel_cached(str(cache_path))
        n_clients = int(panel["client_id"].nunique())
    n_models = (
        sum(1 for p in cfg.models_dir.iterdir() if p.is_file() and p.suffix == ".joblib")
        if cfg.models_dir.exists()
        else 0
    )
    return HealthResponse(
        status="ok",
        version=__version__,
        cached_clients_count=n_clients,
        model_artifacts_count=n_models,
    )


@app.get("/clients", response_model=list[str])
def list_clients() -> list[str]:
    """List available clients in the cached cohort."""
    cfg = get_app_config()
    panel = _get_panel_df(cfg)
    return sorted(panel["client_id"].astype(str).unique().tolist())


@app.post("/forecast", response_model=ForecastResponse)
def generate_forecast(req: ForecastRequest) -> ForecastResponse:
    """Generate a recursive multi-step demand forecast beyond the latest observation."""
    cfg = get_app_config()
    panel = _get_panel_df(cfg)
    client_df = panel[panel["client_id"] == req.client_id].sort_values("timestamp")
    if client_df.empty:
        raise HTTPException(status_code=404, detail=f"Client '{req.client_id}' not found.")

    local_path = cfg.models_dir / f"local_lightgbm_{req.client_id}.joblib"
    panel_path = cfg.models_dir / "global_panel_lightgbm.joblib"
    if req.model_choice == "local_lightgbm":
        chosen_path, is_panel = local_path, False
    elif req.model_choice == "global_panel_lightgbm":
        chosen_path, is_panel = panel_path, True
    else:
        chosen_path, is_panel = (local_path, False) if local_path.exists() else (panel_path, True)

    try:
        model_obj, meta = load_model_artifact(chosen_path)
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    hist_series = client_df.set_index("timestamp")["consumption_kw"].sort_index()
    try:
        rollout = predict_recursive_horizon(
            model_obj=model_obj,
            metadata=meta,
            history_series=hist_series,
            horizon_steps=req.horizon_steps,
            is_panel_ratio_model=is_panel,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    points = [
        ForecastPoint(
            timestamp=pd.Timestamp(row["timestamp"]).isoformat(),
            horizon_step=int(row["horizon_step"]),
            predicted_kw=round(float(row["predicted_kw"]), 4),
        )
        for _, row in rollout.iterrows()
    ]
    return ForecastResponse(
        client_id=req.client_id,
        model_name=meta.model_name,
        forecast_mode="recursive_multistep",
        forecast_origin=pd.Timestamp(rollout["forecast_origin"].iloc[0]).isoformat(),
        predictions=points,
    )


@app.post("/anomaly/score", response_model=AnomalyScoreResponse)
def score_anomalies(req: AnomalyScoreRequest) -> AnomalyScoreResponse:
    """Score held-out test consumption using validation-calibrated anomaly detectors."""
    cfg = get_app_config()
    panel = _get_panel_df(cfg)
    client_df = panel[panel["client_id"] == req.client_id].sort_values("timestamp")
    if client_df.empty:
        raise HTTPException(status_code=404, detail=f"Client '{req.client_id}' not found.")

    feat_df = build_forecasting_features(
        client_df,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    split = split_chronological(feat_df, train_frac=0.70, val_frac=0.15)

    local_path = cfg.models_dir / f"local_lightgbm_{req.client_id}.joblib"
    panel_path = cfg.models_dir / "global_panel_lightgbm.joblib"
    try:
        if local_path.exists():
            model_obj, meta = load_model_artifact(local_path)
            val_exp = predict_one_step(model_obj, meta, split.val)
            test_exp = predict_one_step(model_obj, meta, split.test)
        else:
            model_obj, meta = load_model_artifact(panel_path)
            nv, _ = prepare_causal_normalized_panel_features(split.val)
            nt, _ = prepare_causal_normalized_panel_features(split.test)
            val_exp = predict_panel_model(model_obj, meta, nv)
            test_exp = predict_panel_model(model_obj, meta, nt)
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if req.detector == "residual_mad":
        mad_path = cfg.models_dir / f"anomaly_residual_mad_{req.client_id}.joblib"
        if mad_path.exists() and abs(req.z_threshold - 3.5) < 1e-6:
            detector = joblib.load(mad_path)
        else:
            detector = ContextResidualMADDetector(z_threshold=req.z_threshold).fit(
                split.val["timestamp"],
                split.val["consumption_kw"].to_numpy(dtype=np.float64),
                val_exp,
            )
    else:
        if_path = cfg.models_dir / f"anomaly_iforest_{req.client_id}.joblib"
        if if_path.exists() and abs(req.contamination - 0.01) < 1e-6:
            detector = joblib.load(if_path)
        else:
            detector = ContextIsolationForestDetector(
                contamination=req.contamination, random_seed=cfg.random_seed
            ).fit(
                split.val["timestamp"],
                split.val["consumption_kw"].to_numpy(dtype=np.float64),
                val_exp,
            )

    scored = detector.score(
        split.test["timestamp"],
        split.test["consumption_kw"].to_numpy(dtype=np.float64),
        test_exp,
    )
    alerts_df = build_anomaly_alert_table(scored).head(req.limit)
    alerts = [
        AnomalyAlertItem(
            timestamp=pd.Timestamp(row["timestamp"]).isoformat(),
            observed_kw=round(float(row["observed_kw"]), 4),
            expected_kw=round(float(row["expected_kw"]), 4),
            residual_kw=round(float(row["residual_kw"]), 4),
            anomaly_score=round(float(row["anomaly_score"]), 4),
            threshold=round(float(row["threshold"]), 4),
            explanation=str(row["explanation"]),
        )
        for _, row in alerts_df.iterrows()
    ]
    return AnomalyScoreResponse(
        client_id=req.client_id,
        detector=req.detector,
        scored_intervals=int(len(scored)),
        flagged_count=int(scored["is_anomaly"].sum()),
        note="Flags indicate statistical unusualness only; requires human investigation.",
        alerts=alerts,
    )
