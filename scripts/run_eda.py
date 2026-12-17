"""CLI script to run reproducible exploratory data analysis on the UCI dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.config import load_config
from wattwise.data.eda import run_eda_pipeline
from wattwise.data.loader import find_raw_dataset_file, load_raw_consumption
from wattwise.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for EDA execution."""
    parser = argparse.ArgumentParser(description="Run WattWise ML exploratory data analysis.")
    parser.add_argument(
        "--raw-file",
        type=Path,
        default=None,
        help="Optional explicit path to LD2011_2014.txt.",
    )
    parser.add_argument(
        "--clients",
        type=str,
        default=None,
        help="Optional comma-separated subset of client IDs (default: all clients).",
    )
    return parser.parse_args()


def main() -> int:
    """Load dataset, run EDA summary and figures, and write report."""
    args = parse_args()
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    raw_file = find_raw_dataset_file(config.data_raw_dir, explicit_path=args.raw_file)
    selected_clients = (
        [c.strip() for c in args.clients.split(",") if c.strip()] if args.clients else None
    )
    df = load_raw_consumption(raw_file, clients=selected_clients)

    report_path = config.reports_dir / "eda_report.md"
    summary, _, figure_paths = run_eda_pipeline(
        df=df,
        figures_dir=config.figures_dir,
        metrics_dir=config.metrics_dir,
        report_path=report_path,
    )
    logger.info(
        "EDA complete: %d rows x %d clients | active_from_start=%d | leading_zero_clients=%d | figures=%d",
        summary.n_rows,
        summary.n_clients,
        summary.clients_active_from_start,
        summary.clients_with_leading_zeros,
        len(figure_paths),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
