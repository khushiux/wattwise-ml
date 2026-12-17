"""Unit tests for dataset loading, download safety, and validation (synthetic fixtures)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import requests

from wattwise.data.download import (
    DatasetDownloadError,
    _safe_extract_member,
    download_uci_dataset,
)
from wattwise.data.loader import (
    find_raw_dataset_file,
    inspect_raw_header,
    load_raw_consumption,
)
from wattwise.data.validation import save_validation_report, validate_consumption_dataframe


def _write_synthetic_uci_file(path: Path) -> Path:
    """Create a small synthetic semicolon/decimal-comma dataset mimicking UCI format."""
    content = (
        '"";"MT_001";"MT_002"\n'
        '"2012-01-01 00:15:00";12,5;0\n'
        '"2012-01-01 00:30:00";14,25;\n'
        '"2012-01-01 00:45:00";0;5,5\n'
    )
    path.write_text(content, encoding="utf-8")
    return path


def test_inspect_and_load_semicolon_decimal_comma_file(tmp_path: Path) -> None:
    """Verify semicolon-delimited European decimal-comma files parse cleanly."""
    raw_file = _write_synthetic_uci_file(tmp_path / "LD2011_2014.txt")
    header = inspect_raw_header(raw_file)
    assert header.delimiter == ";"
    assert header.decimal_separator == ","
    assert header.client_columns == ["MT_001", "MT_002"]

    df = load_raw_consumption(raw_file)
    assert list(df.columns) == ["MT_001", "MT_002"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.loc[pd.Timestamp("2012-01-01 00:15:00"), "MT_001"] == pytest.approx(12.5)
    assert pd.isna(df.loc[pd.Timestamp("2012-01-01 00:30:00"), "MT_002"])
    # Genuine zero must remain 0.0, not NaN
    assert df.loc[pd.Timestamp("2012-01-01 00:45:00"), "MT_001"] == pytest.approx(0.0)


def test_detect_decimal_comma_when_leading_rows_are_zeros(tmp_path: Path) -> None:
    """Verify decimal comma detection works even when early rows contain only zeros."""
    lines = ['"";"MT_001";"MT_002"']
    for i in range(60):
        lines.append(f'"2011-01-01 {i // 4:02d}:{(i % 4) * 15:02d}:00";0;0')
    lines.extend(['"2011-01-02 00:00:00";16,5;34,25'] * 20)
    raw_file = tmp_path / "leading_zeros.txt"
    raw_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    header = inspect_raw_header(raw_file)
    assert header.decimal_separator == ","
    df = load_raw_consumption(raw_file)
    assert df.iloc[-1]["MT_001"] == pytest.approx(16.5)
    assert df.iloc[-1]["MT_002"] == pytest.approx(34.25)


def test_load_subset_of_clients_and_reject_unknown_client(tmp_path: Path) -> None:
    """Verify selective client loading and error on unknown client IDs."""
    raw_file = _write_synthetic_uci_file(tmp_path / "LD2011_2014.txt")
    df_subset = load_raw_consumption(raw_file, clients=["MT_002"])
    assert list(df_subset.columns) == ["MT_002"]

    with pytest.raises(ValueError, match="not found"):
        load_raw_consumption(raw_file, clients=["MT_999"])


def test_find_raw_dataset_file_raises_helpful_error_when_missing(tmp_path: Path) -> None:
    """Verify missing raw dataset raises FileNotFoundError with manual instructions."""
    with pytest.raises(FileNotFoundError, match="Manual Download Instructions"):
        find_raw_dataset_file(tmp_path)


def test_download_failure_raises_without_synthetic_fallback(monkeypatch, tmp_path: Path) -> None:
    """Verify network failure raises DatasetDownloadError rather than generating fake data."""

    def _fail_get(*args, **kwargs):
        raise requests.ConnectionError("Simulated offline failure")

    monkeypatch.setattr(requests, "get", _fail_get)

    with pytest.raises(DatasetDownloadError, match="Manual Download Instructions"):
        download_uci_dataset(tmp_path)


def test_safe_extract_member_blocks_path_traversal(tmp_path: Path) -> None:
    """Verify zip extraction flattens safely inside destination directory."""
    zip_path = tmp_path / "test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../../evil.txt", "data")

    dest = tmp_path / "dest"
    dest.mkdir()
    with zipfile.ZipFile(zip_path, "r") as zf:
        extracted = _safe_extract_member(zf, "../../evil.txt", dest)
    assert extracted.parent == dest.resolve()
    assert extracted.name == "evil.txt"


def test_validation_detects_quality_issues_and_saves_json(tmp_path: Path) -> None:
    """Verify validator reports duplicates, gaps, non-monotonic order, negatives, and constants."""
    timestamps = pd.to_datetime(
        [
            "2012-01-01 00:00:00",
            "2012-01-01 00:15:00",
            "2012-01-01 00:15:00",  # duplicate
            "2012-01-01 00:45:00",  # 30-min gap
            "2012-01-01 00:30:00",  # out-of-order step
        ]
    )
    df = pd.DataFrame(
        {
            "MT_001": [10.0, 12.0, 12.0, -1.0, float("nan")],
            "MT_ZERO": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=timestamps,
    )
    df.index.name = "timestamp"

    report = validate_consumption_dataframe(df, expected_freq="15min", source_path="synthetic_test")
    assert report.n_rows == 5
    assert report.n_clients == 2
    assert report.duplicate_timestamps == 1
    assert report.is_monotonic_increasing is False
    assert report.non_monotonic_steps >= 1
    assert report.missing_gap_intervals >= 1
    assert report.total_missing_cells == 1
    assert report.negative_value_count == 1
    assert "MT_ZERO" in report.constant_clients
    assert "MT_ZERO" in report.all_zero_clients

    out_path = save_validation_report(report, tmp_path / "validation.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["duplicate_timestamps"] == 1
    assert loaded["negative_value_count"] == 1
