"""CLI script to fit anomaly detectors and run synthetic & real-test evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.anomaly.evaluation import run_anomaly_benchmark_and_save
from wattwise.config import load_config
from wattwise.data.features import DEFAULT_LAGS, DEFAULT_ROLLING_WINDOWS, build_forecasting_features
from wattwise.data.preprocessing import split_chronological
from wattwise.forecasting.predict import load_model_artifact, predict_one_step
from wattwise.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for anomaly detector training and evaluation."""
    parser = argparse.ArgumentParser(description="Train & evaluate WattWise ML anomaly detectors.")
    parser.add_argument("--primary-client", type=str, default="MT_309")
    parser.add_argument("--z-threshold", type=float, default=3.5)
    parser.add_argument("--contamination", type=float, default=0.01)
    return parser.parse_args()


def main() -> int:
    """Fit context-aware anomaly detectors on validation residuals and evaluate."""
    args = parse_args()
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    cache_path = config.data_processed_dir / "panel_cohort.parquet"
    panel_df = pd.read_parquet(cache_path)
    client_raw = panel_df[panel_df["client_id"] == args.primary_client].copy()
    feat_df = build_forecasting_features(
        client_raw,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        drop_na_rows=True,
    )
    split = split_chronological(feat_df, train_frac=0.70, val_frac=0.15)

    model_path = config.models_dir / f"local_lightgbm_{args.primary_client}.joblib"
    model_obj, metadata = load_model_artifact(model_path)
    val_expected = predict_one_step(model_obj, metadata, split.val)
    test_expected = predict_one_step(model_obj, metadata, split.test)

    report = run_anomaly_benchmark_and_save(
        val_df=split.val,
        val_expected_kw=val_expected,
        test_df=split.test,
        test_expected_kw=test_expected,
        models_dir=config.models_dir,
        figures_dir=config.figures_dir,
        metrics_dir=config.metrics_dir,
        primary_client=args.primary_client,
        z_threshold=args.z_threshold,
        contamination=args.contamination,
        random_seed=config.random_seed,
    )

    for det_name, m in report["synthetic_benchmark"].items():
        logger.info(
            "SYNTHETIC ANOMALY | %-22s | P=%.3f | R=%.3f | F1=%.3f | FPR=%.4f | scenarios=%s",
            det_name,
            m["precision"],
            m["recall"],
            m["f1_score"],
            m["false_positive_rate"],
            m["scenario_recall"],
        )
    real_mon = report["real_held_out_test_monitoring"]
    logger.info(
        "REAL TEST MONITOR | MAD flagged=%d (%.2f%%) | iForest flagged=%d (%.2f%%)",
        real_mon["residual_mad_flagged_count"],
        real_mon["residual_mad_flagged_pct"],
        real_mon["isolation_forest_flagged_count"],
        real_mon["isolation_forest_flagged_pct"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
