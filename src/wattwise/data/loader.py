"""Safe raw dataset inspection and loading for ElectricityLoadDiagrams20112014."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wattwise.data.download import DEFAULT_RAW_FILENAME, manual_download_instructions

logger = logging.getLogger("wattwise.data.loader")


@dataclass(frozen=True)
class RawHeaderInfo:
    """Structural metadata inspected from the top lines of a raw text file."""

    file_path: Path
    file_size_bytes: int
    delimiter: str
    decimal_separator: str
    timestamp_column: str
    client_columns: list[str]
    first_data_timestamp: str | None


def find_raw_dataset_file(raw_dir: Path, explicit_path: Path | None = None) -> Path:
    """Locate the raw consumption dataset file or raise a helpful FileNotFoundError."""
    if explicit_path is not None:
        candidate = explicit_path.expanduser().resolve()
        if not candidate.exists():
            raise FileNotFoundError(
                f"Configured raw dataset file not found: {candidate}\n\n"
                f"{manual_download_instructions(raw_dir)}"
            )
        return candidate

    default_path = (raw_dir / DEFAULT_RAW_FILENAME).resolve()
    if default_path.exists():
        return default_path

    if raw_dir.exists():
        txt_files = sorted(raw_dir.glob("*.txt"))
        if txt_files:
            return txt_files[0].resolve()

    raise FileNotFoundError(
        f"No raw dataset file found in {raw_dir.resolve()}.\n\n"
        f"{manual_download_instructions(raw_dir)}"
    )


def _detect_delimiter(header_line: str) -> str:
    """Detect whether the file uses ';' or ',' as the column delimiter."""
    semicolons = header_line.count(";")
    commas = header_line.count(",")
    if semicolons >= commas and semicolons > 0:
        return ";"
    if commas > 0:
        return ","
    raise ValueError("Unable to detect delimiter (expected ';' or ',') in raw dataset header.")


def _detect_decimal_separator(data_lines: list[str], delimiter: str) -> str:
    """Detect whether numeric fields use European decimal commas or dots."""
    comma_decimal_pattern = re.compile(r"-?\d+,\d+")
    dot_decimal_pattern = re.compile(r"-?\d+\.\d+")
    comma_hits = 0
    dot_hits = 0
    for line in data_lines:
        parts = line.split(delimiter)[1:]
        for token in parts:
            cleaned = token.strip().strip('"').strip("'")
            if not cleaned:
                continue
            if comma_decimal_pattern.fullmatch(cleaned):
                comma_hits += 1
            elif dot_decimal_pattern.fullmatch(cleaned):
                dot_hits += 1
    if comma_hits > dot_hits:
        return ","
    if dot_hits > comma_hits:
        return "."
    return "."


def inspect_raw_header(file_path: Path, sample_lines: int = 50) -> RawHeaderInfo:
    """Inspect file delimiter, decimal format, and client columns without loading full data."""
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset file does not exist: {file_path}")

    file_size = file_path.stat().st_size
    lines: list[str] = []
    with file_path.open("r", encoding="utf-8-sig") as handle:
        for _ in range(sample_lines + 1):
            line = handle.readline()
            if not line:
                break
            stripped = line.strip()
            if stripped:
                lines.append(stripped)

        if len(lines) < 2:
            raise ValueError(
                f"Raw dataset file {file_path} must contain a header and at least one row."
            )

        header_line = lines[0]
        data_lines = lines[1:]
        delimiter = _detect_delimiter(header_line)

        # If early rows are all integer zeros (common in UCI 2011 start), sample later offsets.
        if file_size > 1024 and all(
            "," not in ln.split(delimiter, 1)[-1] and "." not in ln.split(delimiter, 1)[-1]
            for ln in data_lines
        ):
            for frac in (0.25, 0.5, 0.75):
                handle.seek(int(file_size * frac))
                handle.readline()  # discard partial line
                for _ in range(5):
                    extra = handle.readline()
                    if not extra:
                        break
                    extra_stripped = extra.strip()
                    if extra_stripped:
                        data_lines.append(extra_stripped)

    decimal_sep = _detect_decimal_separator(data_lines, delimiter)

    raw_columns = [col.strip().strip('"').strip("'") for col in header_line.split(delimiter)]
    if len(raw_columns) < 2:
        raise ValueError(f"Expected timestamp + >=1 client column, found: {raw_columns}")

    timestamp_col = raw_columns[0] or "Unnamed: 0"
    client_cols = [col for col in raw_columns[1:] if col]
    first_ts = lines[1].split(delimiter)[0].strip().strip('"').strip("'")

    return RawHeaderInfo(
        file_path=file_path,
        file_size_bytes=file_size,
        delimiter=delimiter,
        decimal_separator=decimal_sep,
        timestamp_column=timestamp_col,
        client_columns=client_cols,
        first_data_timestamp=first_ts,
    )


def load_raw_consumption(
    file_path: Path,
    clients: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load electricity consumption readings from the raw UCI text file.

    Preserves missing values (NaN) and genuine zeros without silent imputation.
    Returns a DataFrame indexed by ``timestamp`` (``DatetimeIndex``) with
    float64 client columns.
    """
    header_info = inspect_raw_header(file_path)

    if clients is not None:
        missing_clients = sorted(set(clients) - set(header_info.client_columns))
        if missing_clients:
            raise ValueError(
                f"Requested client(s) not found in dataset: {missing_clients}. "
                f"Available count: {len(header_info.client_columns)}"
            )
        selected_clients = list(dict.fromkeys(clients))
        usecols = [0] + [header_info.client_columns.index(c) + 1 for c in selected_clients]
    else:
        selected_clients = header_info.client_columns
        usecols = None

    logger.info(
        "Loading %s (delimiter=%r, decimal=%r, clients=%d, nrows=%s)...",
        file_path.name,
        header_info.delimiter,
        header_info.decimal_separator,
        len(selected_clients),
        nrows if nrows is not None else "all",
    )

    df = pd.read_csv(
        file_path,
        sep=header_info.delimiter,
        decimal=header_info.decimal_separator,
        usecols=usecols,
        nrows=nrows,
        low_memory=False,
    )

    raw_ts_col = df.columns[0]
    df = df.rename(columns={raw_ts_col: "timestamp"})
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(parsed_ts.isna().sum())
    if invalid_ts_count > 0:
        logger.warning("Found %d unparseable timestamps; dropping invalid timestamp rows.", invalid_ts_count)
        df = df.loc[parsed_ts.notna()].copy()
        parsed_ts = parsed_ts.loc[parsed_ts.notna()]

    df["timestamp"] = parsed_ts
    df = df.set_index("timestamp")
    df.index.name = "timestamp"

    coerced_total = 0
    for col in df.columns:
        before_na = int(df[col].isna().sum())
        numeric_series = pd.to_numeric(df[col], errors="coerce").astype("float64")
        after_na = int(numeric_series.isna().sum())
        if after_na > before_na:
            coerced_total += after_na - before_na
        df[col] = numeric_series

    if coerced_total > 0:
        logger.warning(
            "Coerced %d non-numeric reading(s) to NaN while parsing client columns.",
            coerced_total,
        )

    return df
