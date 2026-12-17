"""CLI script to compute SHAP global, local, and regime explainability artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.config import load_config
from wattwise.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, build_forecasting_features
from wattwise.data.preprocessing import split_chronological
from wattwise.explainability.shap_explainer import generate_shap_report_and_figures
from wattwise.forecasting.predict import load_model_artifact
from wattwise.utils.logging_config import setup_logging


def main() -> int:
    """Compute SHAP global & regime attribution on a sample of held-out test rows."""
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    primary_client = config.default_client
    panel_df = pd.read_parquet(config.data_processed_dir / "panel_cohort.parquet")
    client_raw = panel_df[panel_df["client_id"] == primary_client].copy()
    if client_raw.empty:
        available = sorted(panel_df["client_id"].astype(str).unique().tolist())
        raise ValueError(
            f"Client '{primary_client}' not found in panel cache. Available: {available}"
        )
    feat_df = build_forecasting_features(
        client_raw,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    split = split_chronological(feat_df, train_frac=0.70, val_frac=0.15)

    model_obj, metadata = load_model_artifact(
        config.models_dir / f"local_lightgbm_{primary_client}.joblib"
    )
    X_test = split.test[metadata.feature_names]
    sample_idx = X_test.index[:: max(1, len(X_test) // 1000)][:1000]
    X_sample = X_test.loc[sample_idx].reset_index(drop=True)

    summary = generate_shap_report_and_figures(
        model_obj=model_obj,
        X_sample=X_sample,
        figures_dir=config.figures_dir,
        metrics_dir=config.metrics_dir,
        model_label=metadata.model_name,
    )
    top3 = summary["global_importance"][:3]
    logger.info("Top 3 SHAP features: %s", top3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
