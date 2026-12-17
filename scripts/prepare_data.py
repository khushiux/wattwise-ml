"""CLI script to preprocess a stratified client cohort into a cached Parquet panel."""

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
from wattwise.data.loader import find_raw_dataset_file, load_raw_consumption
from wattwise.data.preprocessing import (
    preprocess_panel,
    save_preprocessed_cache,
    select_stratified_cohort,
)
from wattwise.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for data preparation."""
    parser = argparse.ArgumentParser(description="Preprocess and cache WattWise ML client cohort.")
    parser.add_argument(
        "--n-clients",
        type=int,
        default=20,
        help="Number of stratified clients to include in the panel cohort.",
    )
    parser.add_argument(
        "--clients",
        type=str,
        default=None,
        help="Optional explicit comma-separated client IDs (overrides stratified cohort selection).",
    )
    parser.add_argument(
        "--primary-client",
        type=str,
        default="MT_309",
        help="Ensure this primary representative client is included in the cohort.",
    )
    return parser.parse_args()


def main() -> int:
    """Run cohort selection, leakage-safe preprocessing, and Parquet caching."""
    args = parse_args()
    config = load_config()
    config.ensure_directories()
    logger = setup_logging(level=config.log_level, log_file=config.logs_dir / "wattwise.log")

    if args.clients:
        selected_clients = [c.strip() for c in args.clients.split(",") if c.strip()]
    else:
        eda_csv = config.metrics_dir / "client_eda_summary.csv"
        if not eda_csv.exists():
            raise FileNotFoundError(
                f"Expected EDA summary at {eda_csv}. Run `python scripts/run_eda.py` first."
            )
        summary_df = pd.read_csv(eda_csv)
        selected_clients = select_stratified_cohort(summary_df, n_clients=args.n_clients)
        if args.primary_client and args.primary_client not in selected_clients:
            if args.primary_client in set(summary_df["client_id"]):
                selected_clients.append(args.primary_client)

    raw_file = find_raw_dataset_file(config.data_raw_dir)
    wide_df = load_raw_consumption(raw_file, clients=selected_clients)
    panel_df, stats_list = preprocess_panel(
        wide_df=wide_df,
        clients=selected_clients,
        expected_freq="15min",
        duplicate_policy="mean",
        trim_leading_zeros=True,
        max_causal_ffill_steps=0,
    )

    parquet_path, stats_path = save_preprocessed_cache(
        panel_df=panel_df,
        stats_list=stats_list,
        output_dir=config.data_processed_dir,
        name="panel_cohort",
    )

    manifest = {
        "clients": selected_clients,
        "primary_client": args.primary_client,
        "n_clients": len(selected_clients),
        "total_panel_rows": int(len(panel_df)),
        "parquet_path": str(parquet_path),
        "stats_path": str(stats_path),
    }
    (config.data_processed_dir / "cohort_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logger.info(
        "Prepared %d clients (%d total rows). Cached at %s",
        len(selected_clients),
        len(panel_df),
        parquet_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
