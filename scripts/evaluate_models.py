"""CLI script to evaluate forecasting models and calibrate/test CQR & ACI uncertainty."""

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
from wattwise.forecasting.evaluation import run_full_forecast_evaluation
from wattwise.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for forecast evaluation and uncertainty calibration."""
    parser = argparse.ArgumentParser(description="Evaluate WattWise ML forecasters and intervals.")
    parser.add_argument("--primary-client", type=str, default="MT_309")
    parser.add_argument("--alpha", type=float, default=0.10, help="Miscoverage level (0.10 = 90% PI).")
    return parser.parse_args()


def main() -> int:
    """Run forecast evaluation, CQR/ACI uncertainty calibration, and generate plots."""
    args = parse_args()
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    cache_path = config.data_processed_dir / "panel_cohort.parquet"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Preprocessed cache missing at {cache_path}. Run `python scripts/prepare_data.py` first."
        )
    panel_df = pd.read_parquet(cache_path)

    manifest_path = config.data_raw_dir / "dataset_manifest.json"
    dataset_sha256 = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("sha256_extracted", "")
        if manifest_path.exists()
        else ""
    )

    report = run_full_forecast_evaluation(
        panel_df=panel_df,
        models_dir=config.models_dir,
        figures_dir=config.figures_dir,
        metrics_dir=config.metrics_dir,
        primary_client=args.primary_client,
        dataset_sha256=dataset_sha256,
        alpha=args.alpha,
        random_seed=config.random_seed,
    )

    for method_key in ("split_conformal", "cqr_lgbm", "aci_online"):
        m = report[method_key]["test"]
        logger.info(
            "UNCERTAINTY TEST | %-16s | coverage=%.2f%% (target %.1f%%) | avg_width=%.3f kW | winkler=%.3f",
            method_key,
            m["empirical_coverage_pct"],
            m["target_coverage_pct"],
            m["average_width_kw"],
            m["winkler_score"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
