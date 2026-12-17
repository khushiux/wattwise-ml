"""Forecasting baselines, ML training, prediction, evaluation, and uncertainty modules."""

from wattwise.forecasting.baselines import (
    BaselineSpec,
    evaluate_persistence_and_seasonal_naive,
    predict_persistence,
    predict_seasonal_naive,
)
from wattwise.forecasting.predict import (
    ModelLoadError,
    load_model_artifact,
    predict_direct_horizon,
    predict_one_step,
    predict_panel_model,
    predict_recursive_horizon,
)
from wattwise.forecasting.train import (
    ModelArtifactMetadata,
    RidgeLGBMHybrid,
    compute_regression_metrics,
    train_all_forecasters,
)

__all__ = [
    "BaselineSpec",
    "ModelArtifactMetadata",
    "ModelLoadError",
    "RidgeLGBMHybrid",
    "compute_regression_metrics",
    "evaluate_persistence_and_seasonal_naive",
    "load_model_artifact",
    "predict_direct_horizon",
    "predict_one_step",
    "predict_panel_model",
    "predict_persistence",
    "predict_recursive_horizon",
    "predict_seasonal_naive",
    "train_all_forecasters",
]
