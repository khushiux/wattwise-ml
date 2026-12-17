"""Leakage-safe preprocessing, active-window trimming, and chronological splitting."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("wattwise.data.preprocessing")


@dataclass(frozen=True)
class ClientPreprocessingStats:
    """Audit record of preprocessing transformations for one client series."""

    client_id: str
    raw_rows: int
    duplicates_removed: int
    reindexed_gaps_inserted: int
    leading_zero_rows_trimmed: int
    raw_missing_count: int
    causal_ffill_count: int
    remaining_missing_count: int
    output_rows: int
    start_timestamp: str | None
    end_timestamp: str | None


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for strict non-overlapping chronological train/val/test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str


def select_stratified_cohort(
    client_summary: pd.DataFrame,
    n_clients: int = 20,
    min_active_rows: int = 50000,
    max_active_zero_pct: float = 25.0,
) -> list[str]:
    """Select a diverse cohort across consumption scales from EDA summary stats."""
    eligible = client_summary[
        (client_summary["n_obs"] - client_summary["leading_zero_rows"] >= min_active_rows)
        & (client_summary["active_zero_pct"] <= max_active_zero_pct)
    ].sort_values("mean_kw")

    if eligible.empty:
        raise ValueError("No clients satisfy the minimum active history and zero-rate criteria.")

    n_pick = min(n_clients, len(eligible))
    indices = np.linspace(0, len(eligible) - 1, num=n_pick, dtype=int)
    selected = eligible.iloc[np.unique(indices)]["client_id"].astype(str).tolist()
    return selected


def preprocess_single_client(
    series: pd.Series,
    client_id: str,
    expected_freq: str = "15min",
    duplicate_policy: str = "mean",
    trim_leading_zeros: bool = True,
    max_causal_ffill_steps: int = 0,
) -> tuple[pd.DataFrame, ClientPreprocessingStats]:
    """Clean and standardize one client's consumption series without future leakage.

    Parameters
    ----------
    series:
        Raw consumption series indexed by timestamps.
    client_id:
        Identifier for the meter/client.
    expected_freq:
        Target regular sampling frequency (default ``"15min"``).
    duplicate_policy:
        How duplicate timestamps are resolved: ``"mean"`` or ``"first"``.
    trim_leading_zeros:
        If True, drop leading zero rows strictly prior to the first positive reading
        (reflecting pre-onboarding intervals documented in Phase 3 EDA).
    max_causal_ffill_steps:
        Maximum consecutive missing steps allowed to be forward-filled using past
        observations only. Defaults to ``0`` (preserve NaNs untouched; never backfill).
    """
    if series.empty:
        raise ValueError(f"Client series '{client_id}' is empty.")
    if duplicate_policy not in {"mean", "first"}:
        raise ValueError("duplicate_policy must be 'mean' or 'first'.")
    if max_causal_ffill_steps < 0:
        raise ValueError("max_causal_ffill_steps must be >= 0.")

    work = series.copy()
    work.index = pd.to_datetime(work.index)
    raw_rows = len(work)

    # 1. Sort chronologically before duplicate handling
    work = work.sort_index(kind="mergesort")

    # 2. Resolve duplicate timestamps deterministically
    dup_mask = work.index.duplicated(keep="first")
    duplicates_removed = int(dup_mask.sum())
    if duplicates_removed > 0:
        if duplicate_policy == "mean":
            work = work.groupby(level=0).mean()
        else:
            work = work[~dup_mask]

    # 3. Reindex onto regular grid so missing timestamps become explicit NaNs (not silent drops)
    full_index = pd.date_range(start=work.index.min(), end=work.index.max(), freq=expected_freq)
    reindexed_gaps = max(0, len(full_index) - len(work))
    work = work.reindex(full_index)

    # 4. Optionally trim continuous leading zero block (pre-onboarding period)
    leading_zero_rows_trimmed = 0
    if trim_leading_zeros:
        positive_idx = work.index[work > 0]
        if len(positive_idx) == 0:
            raise ValueError(f"Client '{client_id}' has no positive readings to define active start.")
        first_positive_ts = positive_idx[0]
        leading_zero_rows_trimmed = int((work.index < first_positive_ts).sum())
        work = work.loc[first_positive_ts:]

    # 5. Track missingness explicitly before optional causal forward-fill (never bfill!)
    is_missing_raw = work.isna()
    raw_missing_count = int(is_missing_raw.sum())
    causal_ffill_count = 0

    if max_causal_ffill_steps > 0 and raw_missing_count > 0:
        filled = work.ffill(limit=max_causal_ffill_steps)
        causal_ffill_count = int(raw_missing_count - filled.isna().sum())
        work = filled

    remaining_missing_count = int(work.isna().sum())

    out_df = pd.DataFrame(
        {
            "timestamp": work.index,
            "client_id": client_id,
            "consumption_kw": work.astype("float64").to_numpy(),
            "is_missing_raw": is_missing_raw.astype("int8").to_numpy(),
        }
    )

    stats = ClientPreprocessingStats(
        client_id=client_id,
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        reindexed_gaps_inserted=reindexed_gaps,
        leading_zero_rows_trimmed=leading_zero_rows_trimmed,
        raw_missing_count=raw_missing_count,
        causal_ffill_count=causal_ffill_count,
        remaining_missing_count=remaining_missing_count,
        output_rows=len(out_df),
        start_timestamp=work.index.min().isoformat() if len(work) else None,
        end_timestamp=work.index.max().isoformat() if len(work) else None,
    )
    return out_df, stats


def preprocess_panel(
    wide_df: pd.DataFrame,
    clients: list[str] | None = None,
    expected_freq: str = "15min",
    duplicate_policy: str = "mean",
    trim_leading_zeros: bool = True,
    max_causal_ffill_steps: int = 0,
) -> tuple[pd.DataFrame, list[ClientPreprocessingStats]]:
    """Preprocess multiple client columns into a clean, chronologically ordered panel DataFrame."""
    if wide_df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    selected = list(wide_df.columns) if clients is None else list(dict.fromkeys(clients))
    missing = sorted(set(selected) - set(wide_df.columns))
    if missing:
        raise ValueError(f"Requested client(s) missing from DataFrame: {missing}")

    frames: list[pd.DataFrame] = []
    stats_list: list[ClientPreprocessingStats] = []
    for cid in selected:
        client_df, stats = preprocess_single_client(
            series=wide_df[cid],
            client_id=str(cid),
            expected_freq=expected_freq,
            duplicate_policy=duplicate_policy,
            trim_leading_zeros=trim_leading_zeros,
            max_causal_ffill_steps=max_causal_ffill_steps,
        )
        frames.append(client_df)
        stats_list.append(stats)

    panel = pd.concat(frames, ignore_index=True)
    panel["client_id"] = panel["client_id"].astype("string")
    panel = panel.sort_values(["client_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    logger.info(
        "Preprocessed %d client(s): %d total panel rows.",
        len(selected),
        len(panel),
    )
    return panel, stats_list


def split_chronological(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    timestamp_col: str = "timestamp",
    group_col: str | None = "client_id",
) -> ChronologicalSplit:
    """Split time-series data into strictly ordered Train / Validation / Test sets.

    When ``group_col`` is present in ``df``, splits each client's own active timeline
    chronologically by ``train_frac`` and ``val_frac`` so every observed client has
    matching earlier-train, middle-val, and final-test periods without shuffling.
    """
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0):
        raise ValueError("train_frac and val_frac must lie strictly between 0 and 1.")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must leave > 0 fraction for test set.")

    def _split_one(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        ordered = part.sort_values(timestamp_col, kind="mergesort")
        n = len(ordered)
        if n < 10:
            raise ValueError(f"Need at least 10 rows to perform train/val/test split; got {n}.")
        train_end_idx = int(n * train_frac)
        val_end_idx = int(n * (train_frac + val_frac))
        if train_end_idx <= 0 or val_end_idx <= train_end_idx or val_end_idx >= n:
            raise ValueError(f"Split indices invalid for length {n}: {train_end_idx}, {val_end_idx}.")
        return (
            ordered.iloc[:train_end_idx],
            ordered.iloc[train_end_idx:val_end_idx],
            ordered.iloc[val_end_idx:],
        )

    if group_col and group_col in df.columns:
        tr_parts, va_parts, te_parts = [], [], []
        for _, group in df.groupby(group_col, sort=False):
            tr, va, te = _split_one(group)
            tr_parts.append(tr)
            va_parts.append(va)
            te_parts.append(te)
        train_df = pd.concat(tr_parts, ignore_index=True)
        val_df = pd.concat(va_parts, ignore_index=True)
        test_df = pd.concat(te_parts, ignore_index=True)
    else:
        tr, va, te = _split_one(df)
        train_df = tr.reset_index(drop=True)
        val_df = va.reset_index(drop=True)
        test_df = te.reset_index(drop=True)

    return ChronologicalSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        train_start=pd.Timestamp(train_df[timestamp_col].min()).isoformat(),
        train_end=pd.Timestamp(train_df[timestamp_col].max()).isoformat(),
        val_start=pd.Timestamp(val_df[timestamp_col].min()).isoformat(),
        val_end=pd.Timestamp(val_df[timestamp_col].max()).isoformat(),
        test_start=pd.Timestamp(test_df[timestamp_col].min()).isoformat(),
        test_end=pd.Timestamp(test_df[timestamp_col].max()).isoformat(),
    )


def fit_client_scale_stats(
    train_df: pd.DataFrame,
    target_col: str = "consumption_kw",
    group_col: str = "client_id",
) -> pd.DataFrame:
    """Fit per-client mean/std/median/IQR strictly on training data (no val/test leakage)."""
    if train_df.empty:
        raise ValueError("Cannot fit client scale statistics on an empty training DataFrame.")
    grouped = train_df.groupby(group_col, sort=False)[target_col]
    stats = pd.DataFrame(
        {
            "client_id": grouped.mean().index.astype(str),
            "train_mean_kw": grouped.mean().to_numpy(),
            "train_std_kw": grouped.std().fillna(1.0).replace(0.0, 1.0).to_numpy(),
            "train_median_kw": grouped.median().to_numpy(),
            "train_iqr_kw": (grouped.quantile(0.75) - grouped.quantile(0.25))
            .replace(0.0, 1.0)
            .to_numpy(),
        }
    )
    return stats


def save_preprocessed_cache(
    panel_df: pd.DataFrame,
    stats_list: list[ClientPreprocessingStats],
    output_dir: Path,
    name: str = "panel_cohort",
) -> tuple[Path, Path]:
    """Persist preprocessed panel Parquet cache and JSON audit log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"{name}.parquet"
    stats_path = output_dir / f"{name}_preprocessing_stats.json"

    panel_df.to_parquet(parquet_path, index=False)
    stats_path.write_text(
        json.dumps([asdict(s) for s in stats_list], indent=2),
        encoding="utf-8",
    )
    logger.info("Cached preprocessed panel (%d rows) to %s", len(panel_df), parquet_path)
    return parquet_path, stats_path
