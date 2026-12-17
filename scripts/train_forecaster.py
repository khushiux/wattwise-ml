"""CLI script to train the WattWise ML 4-family forecasting suite and save artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.config import load_config
from wattwise.forecasting.train import DIRECT_HORIZON_STEPS, train_all_forecasters
from wattwise.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for forecaster training."""
    parser = argparse.ArgumentParser(description="Train WattWise ML forecasting models.")
    parser.add_argument(
        "--primary-client",
        type=str,
        default="MT_309",
        help="Primary client ID for local model suite (default: MT_309).",
    )
    parser.add_argument(
        "--panel-cache",
        type=Path,
        default=None,
        help="Optional path to preprocessed panel Parquet file.",
    )
    return parser.parse_args()


def main() -> int:
    """Load preprocessed panel cohort, train models, and write training summary."""
    args = parse_args()
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    cache_path = args.panel_cache or (config.data_processed_dir / "panel_cohort.parquet")
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Preprocessed cache not found at {cache_path}. Run `python scripts/prepare_data.py` first."
        )

    manifest_path = config.data_raw_dir / "dataset_manifest.json"
    dataset_sha256 = ""
    if manifest_path.exists():
        dataset_sha256 = json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "sha256_extracted", ""
        )

    logger.info("Loading cached panel data from %s ...", cache_path)
    panel_df = pd.read_parquet(cache_path)

    summary = train_all_forecasters(
        panel_df=panel_df,
        models_dir=config.models_dir,
        primary_client=args.primary_client,
        dataset_sha256=dataset_sha256,
        random_seed=config.random_seed,
        direct_horizons=DIRECT_HORIZON_STEPS,
    )

    out_json = config.metrics_dir / "forecast_training_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Best 1-step model on validation RMSE: %s", summary["best_model_by_val_rmse"])
    for model_name, metrics in summary["validation_comparison"].items():
        logger.info(
            "VAL  | %-24s | MAE=%.3f kW | RMSE=%.3f kW | wMAPE=%.2f%% | MASE=%.3f",
            model_name,
            metrics["mae_kw"],
            metrics["rmse_kw"],
            metrics["wmape_pct"],
            metrics.get("mase_24h", float("nan")),
        )
    for model_name, metrics in summary["test_comparison"].items():
        logger.info(
            "TEST | %-24s | MAE=%.3f kW | RMSE=%.3f kW | wMAPE=%.2f%% | MASE=%.3f",
            model_name,
            metrics["mae_kw"],
            metrics["rmse_kw"],
            metrics["wmape_pct"],
            metrics.get("mase_24h", float("nan")),
        )
    logger.info("Saved training summary to %s", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
