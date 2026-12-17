"""CLI script to acquire, inspect, and validate the UCI electricity dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.config import load_config
from wattwise.data.download import download_uci_dataset
from wattwise.data.loader import find_raw_dataset_file, inspect_raw_header, load_raw_consumption
from wattwise.data.validation import save_validation_report, validate_consumption_dataframe
from wattwise.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset acquisition and validation."""
    parser = argparse.ArgumentParser(
        description="Acquire, inspect, and validate the UCI ElectricityLoadDiagrams20112014 dataset."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and extract the official UCI dataset into data/raw/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if the raw dataset file already exists.",
    )
    parser.add_argument(
        "--raw-file",
        type=Path,
        default=None,
        help="Optional explicit path to raw dataset text file.",
    )
    parser.add_argument(
        "--clients",
        type=str,
        default=None,
        help="Optional comma-separated list of client IDs to validate (default: all clients).",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Load the dataset, run full validation checks, and save JSON report.",
    )
    return parser.parse_args()


def main() -> int:
    """Run dataset inspection, optional download, and validation."""
    args = parse_args()
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    if args.download:
        download_result = download_uci_dataset(config.data_raw_dir, force=args.force)
        logger.info("Download complete: %s", download_result.extracted_file_path)

    raw_file = find_raw_dataset_file(config.data_raw_dir, explicit_path=args.raw_file)
    header = inspect_raw_header(raw_file)
    logger.info(
        "Raw header: file=%s | size=%.2f MB | delimiter=%r | decimal=%r | clients=%d | first_ts=%s",
        header.file_path.name,
        header.file_size_bytes / (1024 * 1024),
        header.delimiter,
        header.decimal_separator,
        len(header.client_columns),
        header.first_data_timestamp,
    )

    if args.validate:
        selected_clients = (
            [c.strip() for c in args.clients.split(",") if c.strip()] if args.clients else None
        )
        df = load_raw_consumption(raw_file, clients=selected_clients)
        report = validate_consumption_dataframe(df, expected_freq="15min", source_path=str(raw_file))
        report_path = save_validation_report(
            report, config.metrics_dir / "data_validation_report.json"
        )
        logger.info(
            "Validation summary: rows=%d | clients=%d | range=%s to %s | monotonic=%s | "
            "duplicates=%d | gap_intervals=%d | missing=%.4f%% | negatives=%d | zeros=%.2f%%",
            report.n_rows,
            report.n_clients,
            report.start_timestamp,
            report.end_timestamp,
            report.is_monotonic_increasing,
            report.duplicate_timestamps,
            report.missing_gap_intervals,
            report.missing_cell_pct,
            report.negative_value_count,
            report.zero_value_pct,
        )
        if report.warnings:
            for item in report.warnings:
                logger.warning("Validation warning: %s", item)
        logger.info("Validation report saved to %s", report_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
