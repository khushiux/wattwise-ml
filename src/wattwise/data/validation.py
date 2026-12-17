"""Dataset validation and data-quality reporting."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("wattwise.data.validation")


@dataclass(frozen=True)
class ValidationReport:
    """Structured summary of raw dataset integrity and quality checks."""

    source_path: str
    is_valid_structure: bool
    n_rows: int
    n_clients: int
    start_timestamp: str | None
    end_timestamp: str | None
    expected_frequency: str
    is_monotonic_increasing: bool
    non_monotonic_steps: int
    duplicate_timestamps: int
    interval_counts_seconds: dict[str, int]
    missing_gap_intervals: int
    total_missing_cells: int
    missing_cell_pct: float
    clients_with_any_missing: int
    negative_value_count: int
    zero_value_count: int
    zero_value_pct: float
    constant_clients: list[str]
    all_zero_clients: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, object]:
        """Convert validation report to a JSON-serializable dictionary."""
        return asdict(self)


def validate_consumption_dataframe(
    df: pd.DataFrame,
    expected_freq: str = "15min",
    source_path: str = "",
) -> ValidationReport:
    """Validate structure, timestamps, intervals, and value sanity on loaded consumption data."""
    if df.empty:
        raise ValueError("Cannot validate an empty consumption DataFrame.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Consumption DataFrame must have a pd.DatetimeIndex.")
    if df.shape[1] == 0:
        raise ValueError("Consumption DataFrame must contain at least one client column.")

    warnings_list: list[str] = []

    idx = df.index
    n_rows, n_clients = df.shape
    duplicate_timestamps = int(idx.duplicated().sum())
    if duplicate_timestamps > 0:
        warnings_list.append(f"Detected {duplicate_timestamps} duplicate timestamp(s).")

    diffs = idx.to_series().diff().dropna()
    non_monotonic_steps = int((diffs <= pd.Timedelta(0)).sum())
    is_monotonic = bool(idx.is_monotonic_increasing)
    if not is_monotonic:
        warnings_list.append(
            f"Timestamps are not strictly monotonic increasing ({non_monotonic_steps} non-positive steps)."
        )

    expected_delta = pd.Timedelta(expected_freq)
    diff_seconds = diffs.dt.total_seconds()
    interval_value_counts = diff_seconds.value_counts().sort_index()
    interval_counts_seconds = {
        str(int(sec) if float(sec).is_integer() else float(sec)): int(cnt)
        for sec, cnt in interval_value_counts.items()
    }
    missing_gap_intervals = int((diffs > expected_delta).sum())
    if missing_gap_intervals > 0:
        warnings_list.append(
            f"Detected {missing_gap_intervals} interval(s) larger than expected {expected_freq}."
        )

    values = df.to_numpy(dtype=np.float64, copy=False)
    total_cells = int(values.size)
    total_missing = int(np.isnan(values).sum())
    missing_pct = round((100.0 * total_missing / total_cells) if total_cells else 0.0, 4)
    clients_with_missing = int(df.isna().any(axis=0).sum())

    non_nan_mask = ~np.isnan(values)
    negative_count = int((values[non_nan_mask] < 0).sum())
    if negative_count > 0:
        warnings_list.append(
            f"Detected {negative_count} negative consumption value(s); verify meter convention."
        )

    zero_count = int((values[non_nan_mask] == 0).sum())
    zero_pct = round((100.0 * zero_count / total_cells) if total_cells else 0.0, 4)

    nunique_per_client = df.nunique(dropna=True)
    constant_clients = [str(col) for col, cnt in nunique_per_client.items() if cnt <= 1]
    all_zero_clients = [
        str(col)
        for col in df.columns
        if df[col].dropna().shape[0] > 0 and bool((df[col].dropna() == 0).all())
    ]

    if constant_clients:
        warnings_list.append(f"Found {len(constant_clients)} constant or empty client series.")

    return ValidationReport(
        source_path=source_path,
        is_valid_structure=True,
        n_rows=n_rows,
        n_clients=n_clients,
        start_timestamp=idx.min().isoformat(),
        end_timestamp=idx.max().isoformat(),
        expected_frequency=expected_freq,
        is_monotonic_increasing=is_monotonic,
        non_monotonic_steps=non_monotonic_steps,
        duplicate_timestamps=duplicate_timestamps,
        interval_counts_seconds=interval_counts_seconds,
        missing_gap_intervals=missing_gap_intervals,
        total_missing_cells=total_missing,
        missing_cell_pct=missing_pct,
        clients_with_any_missing=clients_with_missing,
        negative_value_count=negative_count,
        zero_value_count=zero_count,
        zero_value_pct=zero_pct,
        constant_clients=constant_clients,
        all_zero_clients=all_zero_clients,
        warnings=warnings_list,
    )


def save_validation_report(report: ValidationReport, output_path: Path) -> Path:
    """Persist a ValidationReport as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    logger.info("Saved data validation report to %s", output_path)
    return output_path
