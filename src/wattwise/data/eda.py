"""Reproducible exploratory data analysis (EDA) calculations and plotting."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger("wattwise.data.eda")


@dataclass(frozen=True)
class EdaSummary:
    """Structured EDA findings computed directly from loaded consumption data."""

    n_rows: int
    n_clients: int
    start_timestamp: str
    end_timestamp: str
    total_missing_cells: int
    negative_value_count: int
    overall_zero_pct: float
    clients_with_leading_zeros: int
    clients_active_from_start: int
    clients_near_constant_iqr_zero: int
    client_mean_min_kw: float
    client_mean_median_kw: float
    client_mean_max_kw: float
    representative_clients: dict[str, str]
    representative_acf: dict[str, dict[str, float]]
    yearly_portfolio_mean_kw: dict[str, float]
    yearly_mean_active_clients: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serializable summary."""
        return asdict(self)


def compute_client_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-client descriptive statistics and zero/activation diagnostics."""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Expected non-empty DataFrame with a DatetimeIndex.")

    records: list[dict[str, object]] = []
    n_rows = len(df)
    idx = df.index

    for col in df.columns:
        series = df[col]
        non_na = series.dropna()
        nonzero_mask = series > 0
        nonzero_indices = idx[nonzero_mask.fillna(False)]
        first_nonzero = nonzero_indices.min() if len(nonzero_indices) > 0 else pd.NaT
        last_nonzero = nonzero_indices.max() if len(nonzero_indices) > 0 else pd.NaT

        leading_zero_rows = 0
        if pd.notna(first_nonzero):
            leading_zero_rows = int(idx.get_loc(first_nonzero))
            active_slice = series.loc[first_nonzero:]
            active_zero_pct = float((active_slice == 0).mean() * 100.0)
        else:
            leading_zero_rows = n_rows
            active_zero_pct = 100.0

        q25, q50, q75, q95, q99 = (
            np.nanpercentile(non_na.to_numpy(), [25, 50, 75, 95, 99])
            if len(non_na) > 0
            else (np.nan, np.nan, np.nan, np.nan, np.nan)
        )
        mean_val = float(non_na.mean()) if len(non_na) > 0 else float("nan")
        std_val = float(non_na.std()) if len(non_na) > 1 else 0.0
        iqr_val = float(q75 - q25) if not np.isnan(q75) else 0.0

        records.append(
            {
                "client_id": str(col),
                "n_obs": int(len(non_na)),
                "missing_count": int(series.isna().sum()),
                "zero_count": int((series == 0).sum()),
                "zero_pct": round(float((series == 0).mean() * 100.0), 4),
                "leading_zero_rows": leading_zero_rows,
                "active_zero_pct": round(active_zero_pct, 4),
                "first_nonzero_ts": first_nonzero.isoformat() if pd.notna(first_nonzero) else None,
                "last_nonzero_ts": last_nonzero.isoformat() if pd.notna(last_nonzero) else None,
                "mean_kw": round(mean_val, 4),
                "std_kw": round(std_val, 4),
                "min_kw": round(float(non_na.min()), 4) if len(non_na) > 0 else float("nan"),
                "p25_kw": round(float(q25), 4),
                "median_kw": round(float(q50), 4),
                "p75_kw": round(float(q75), 4),
                "p95_kw": round(float(q95), 4),
                "p99_kw": round(float(q99), 4),
                "max_kw": round(float(non_na.max()), 4) if len(non_na) > 0 else float("nan"),
                "iqr_kw": round(iqr_val, 4),
            }
        )

    return pd.DataFrame(records)


def select_representative_clients(client_summary: pd.DataFrame) -> dict[str, str]:
    """Select diverse representative clients from empirical summary statistics."""
    if client_summary.empty:
        raise ValueError("Client summary table is empty.")

    early_active = client_summary[
        (client_summary["leading_zero_rows"] == 0) & (client_summary["active_zero_pct"] < 5.0)
    ].sort_values("mean_kw")

    if early_active.empty:
        early_active = client_summary.sort_values("mean_kw")

    median_idx = len(early_active) // 2
    full_history_median = str(early_active.iloc[median_idx]["client_id"])
    high_scale = str(early_active.iloc[-1]["client_id"])

    late_starters = client_summary[client_summary["leading_zero_rows"] > 10000].sort_values(
        "leading_zero_rows", ascending=False
    )
    if late_starters.empty:
        late_starters = client_summary.sort_values("leading_zero_rows", ascending=False)
    late_starter = str(late_starters.iloc[0]["client_id"])

    intermittent_candidates = client_summary[
        (client_summary["client_id"] != late_starter) & (client_summary["active_zero_pct"] > 5.0)
    ].sort_values("active_zero_pct", ascending=False)
    if intermittent_candidates.empty:
        intermittent_candidates = client_summary.sort_values("zero_pct", ascending=False)
    intermittent_or_low = str(intermittent_candidates.iloc[0]["client_id"])

    return {
        "full_history_median_scale": full_history_median,
        "high_scale": high_scale,
        "late_starter": late_starter,
        "high_active_zero_rate": intermittent_or_low,
    }


def compute_lag_autocorrelations(
    series: pd.Series,
    lags: tuple[int, ...] = (1, 4, 96, 672),
) -> dict[str, float]:
    """Compute Pearson autocorrelation for specified lag steps on a series."""
    clean = series.dropna()
    result: dict[str, float] = {}
    for lag in lags:
        if len(clean) <= lag + 1 or clean.std() == 0:
            result[f"lag_{lag}"] = float("nan")
        else:
            val = clean.autocorr(lag=lag)
            result[f"lag_{lag}"] = round(float(val), 4) if pd.notna(val) else float("nan")
    return result


def generate_eda_figures(
    df: pd.DataFrame,
    client_summary: pd.DataFrame,
    representative: dict[str, str],
    figures_dir: Path,
) -> list[Path]:
    """Generate and save core EDA diagnostic plots as PNG files."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Aggregate portfolio consumption & active client count (daily resample)
    daily_total_kw = df.sum(axis=1).resample("D").mean()
    daily_active_clients = (df > 0).astype("int8").resample("D").max().sum(axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(daily_total_kw.index, daily_total_kw.values, color="#1f77b4", linewidth=1.1)
    ax1.set_ylabel("Mean Total Demand (kW)")
    ax1.set_title("Portfolio-Wide Daily Average Electricity Demand & Active Clients (2011–2014)")

    ax2.plot(daily_active_clients.index, daily_active_clients.values, color="#2ca02c", linewidth=1.4)
    ax2.set_ylabel("Active Clients (>0 kW)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    p1 = figures_dir / "01_aggregate_historical_consumption.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Missingness & zero-activity heatmap over monthly buckets (sorted by activation date)
    monthly_nonzero_frac = (df > 0).resample("ME").mean()
    ordered_clients = (
        client_summary.sort_values(["leading_zero_rows", "zero_pct"])["client_id"].tolist()
    )
    heatmap_matrix = monthly_nonzero_frac[ordered_clients].T.to_numpy()

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(heatmap_matrix, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_title("Monthly Non-Zero Reading Fraction Across Clients (Sorted by First Non-Zero)")
    ax.set_xlabel("Month Index (2011-01 to 2014-12)")
    ax.set_ylabel("Clients (sorted by activation)")
    month_labels = [d.strftime("%Y-%m") for d in monthly_nonzero_frac.index]
    tick_positions = list(range(0, len(month_labels), max(1, len(month_labels) // 8)))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([month_labels[i] for i in tick_positions], rotation=30, ha="right")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Fraction of intervals > 0 kW")
    fig.tight_layout()
    p2 = figures_dir / "02_zero_and_missingness_patterns.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Representative individual client daily time series
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    rep_items = list(representative.items())
    for ax, (role, cid) in zip(axes.flat, rep_items):
        daily_client = df[cid].resample("D").mean()
        ax.plot(daily_client.index, daily_client.values, linewidth=1.0, color="#0b559f")
        ax.set_title(f"{cid} ({role.replace('_', ' ')})")
        ax.set_ylabel("Daily Mean (kW)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("Representative Client Daily Mean Consumption Profiles", y=1.01)
    fig.tight_layout()
    p3 = figures_dir / "03_representative_clients_timeseries.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Hourly & day-of-week patterns for the representative full-history median client
    focus_client = representative["full_history_median_scale"]
    focus_df = pd.DataFrame({"kw": df[focus_client]})
    focus_df["hour"] = focus_df.index.hour
    focus_df["dow"] = focus_df.index.dayofweek
    focus_df["is_weekend"] = focus_df["dow"] >= 5

    fig, (ax_line, ax_heat) = plt.subplots(1, 2, figsize=(13, 5))
    hourly_split = focus_df.groupby(["hour", "is_weekend"])["kw"].mean().unstack("is_weekend")
    if False in hourly_split.columns:
        ax_line.plot(hourly_split.index, hourly_split[False], marker="o", label="Weekday")
    if True in hourly_split.columns:
        ax_line.plot(hourly_split.index, hourly_split[True], marker="s", label="Weekend")
    ax_line.set_title(f"{focus_client}: Hourly Profile (Weekday vs Weekend)")
    ax_line.set_xlabel("Hour of Day")
    ax_line.set_ylabel("Mean Consumption (kW)")
    ax_line.set_xticks(range(0, 24, 2))
    ax_line.legend()

    pivot_hw = focus_df.pivot_table(index="dow", columns="hour", values="kw", aggfunc="mean")
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot_hw.index = [day_names[i] for i in pivot_hw.index]
    sns.heatmap(pivot_hw, cmap="viridis", ax=ax_heat, cbar_kws={"label": "Mean (kW)"})
    ax_heat.set_title(f"{focus_client}: Day-of-Week × Hour Heatmap")
    ax_heat.set_xlabel("Hour of Day")
    ax_heat.set_ylabel("Day of Week")
    fig.tight_layout()
    p4 = figures_dir / "04_hourly_and_weekly_patterns.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Cross-client scale distribution & within-client distribution
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5))
    positive_means = client_summary["mean_kw"][client_summary["mean_kw"] > 0]
    ax_left.hist(np.log10(positive_means), bins=30, color="#4c72b0", edgecolor="white")
    ax_left.set_title("Distribution of Client Mean Demand (log10 kW)")
    ax_left.set_xlabel("log10(Mean kW)")
    ax_left.set_ylabel("Number of Clients")

    rep_values = df[focus_client].dropna()
    ax_right.hist(rep_values, bins=50, color="#dd8452", edgecolor="white")
    ax_right.set_title(f"{focus_client}: 15-min Consumption Distribution")
    ax_right.set_xlabel("Consumption (kW)")
    ax_right.set_ylabel("Interval Count")
    fig.tight_layout()
    p5 = figures_dir / "05_consumption_distributions.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Autocorrelation up to 1 week (672 lags of 15-min intervals)
    max_lag = min(672, max(10, len(df) // 4))
    lags_to_plot = list(range(1, max_lag + 1))
    focus_series = df[focus_client].dropna()
    acf_vals = [
        float(focus_series.autocorr(lag=lag)) if focus_series.std() > 0 else 0.0
        for lag in lags_to_plot
    ]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(lags_to_plot, acf_vals, color="#1f77b4", linewidth=1.1)
    for marker_lag, label_text, col in (
        (96, "24h (lag=96)", "#d62728"),
        (672, "7d (lag=672)", "#2ca02c"),
    ):
        if marker_lag <= max_lag:
            ax.axvline(marker_lag, color=col, linestyle="--", alpha=0.8, label=label_text)
    ax.set_title(f"{focus_client}: Autocorrelation Across 15-Minute Lags (Up to 7 Days)")
    ax.set_xlabel("Lag (15-minute intervals)")
    ax.set_ylabel("Autocorrelation")
    ax.legend()
    fig.tight_layout()
    p6 = figures_dir / "06_autocorrelation_lags.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(p6)

    logger.info("Generated %d EDA figures in %s", len(saved_paths), figures_dir)
    return saved_paths


def run_eda_pipeline(
    df: pd.DataFrame,
    figures_dir: Path,
    metrics_dir: Path,
    report_path: Path,
) -> tuple[EdaSummary, pd.DataFrame, list[Path]]:
    """Run full EDA analysis, save CSV/JSON summaries, plots, and Markdown report."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    client_summary = compute_client_summary_table(df)
    representative = select_representative_clients(client_summary)

    # Yearly portfolio stats
    portfolio_total = df.sum(axis=1)
    active_counts = (df > 0).sum(axis=1)
    yearly_portfolio_mean = {
        str(year): round(float(val), 2)
        for year, val in portfolio_total.groupby(portfolio_total.index.year).mean().items()
    }
    yearly_active = {
        str(year): round(float(val), 2)
        for year, val in active_counts.groupby(active_counts.index.year).mean().items()
    }

    rep_acf = {
        role: compute_lag_autocorrelations(df[cid])
        for role, cid in representative.items()
    }

    summary = EdaSummary(
        n_rows=int(df.shape[0]),
        n_clients=int(df.shape[1]),
        start_timestamp=df.index.min().isoformat(),
        end_timestamp=df.index.max().isoformat(),
        total_missing_cells=int(df.isna().sum().sum()),
        negative_value_count=int((df.fillna(0.0) < 0).sum().sum()),
        overall_zero_pct=round(float((df == 0).to_numpy().mean() * 100.0), 4),
        clients_with_leading_zeros=int((client_summary["leading_zero_rows"] > 0).sum()),
        clients_active_from_start=int((client_summary["leading_zero_rows"] == 0).sum()),
        clients_near_constant_iqr_zero=int((client_summary["iqr_kw"] == 0).sum()),
        client_mean_min_kw=round(float(client_summary["mean_kw"].min()), 4),
        client_mean_median_kw=round(float(client_summary["mean_kw"].median()), 4),
        client_mean_max_kw=round(float(client_summary["mean_kw"].max()), 4),
        representative_clients=representative,
        representative_acf=rep_acf,
        yearly_portfolio_mean_kw=yearly_portfolio_mean,
        yearly_mean_active_clients=yearly_active,
    )

    client_csv_path = metrics_dir / "client_eda_summary.csv"
    client_summary.to_csv(client_csv_path, index=False)

    summary_json_path = metrics_dir / "eda_summary.json"
    summary_json_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    figure_paths = generate_eda_figures(df, client_summary, representative, figures_dir)
    _write_eda_markdown_report(summary, client_summary, figure_paths, report_path)

    return summary, client_summary, figure_paths


def _write_eda_markdown_report(
    summary: EdaSummary,
    client_summary: pd.DataFrame,
    figure_paths: list[Path],
    report_path: Path,
) -> None:
    """Write a concise EDA report separating observed facts from hypotheses."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    top_5 = client_summary.sort_values("mean_kw", ascending=False).head(5)
    top_5_lines = "\n".join(
        f"| {row['client_id']} | {row['mean_kw']:.2f} | {row['median_kw']:.2f} | "
        f"{row['max_kw']:.2f} | {row['zero_pct']:.2f}% | {row['first_nonzero_ts']} |"
        for _, row in top_5.iterrows()
    )

    yearly_lines = "\n".join(
        f"| {yr} | {summary.yearly_portfolio_mean_kw[yr]:,.2f} | "
        f"{summary.yearly_mean_active_clients[yr]:.2f} |"
        for yr in sorted(summary.yearly_portfolio_mean_kw)
    )

    rep_lines = "\n".join(
        f"- **{role}** (`{cid}`): lag-1 (15m) ACF = `{summary.representative_acf[role]['lag_1']}`, "
        f"lag-4 (1h) = `{summary.representative_acf[role]['lag_4']}`, "
        f"lag-96 (24h) = `{summary.representative_acf[role]['lag_96']}`, "
        f"lag-672 (7d) = `{summary.representative_acf[role]['lag_672']}`"
        for role, cid in summary.representative_clients.items()
    )

    fig_list = "\n".join(f"- `{p.name}`" for p in figure_paths)

    content = f"""# WattWise ML — Exploratory Data Analysis & Data Quality Report

## 1. Observations Directly Supported by the Data

- **Dataset Dimensions:** `{summary.n_rows:,}` timestamps × `{summary.n_clients}` clients (`15-minute` intervals).
- **Timestamp Coverage:** `{summary.start_timestamp}` to `{summary.end_timestamp}`.
- **Missing & Negative Values:** `{summary.total_missing_cells}` explicit `NaN` cells; `{summary.negative_value_count}` negative values.
- **Zero Readings & Client Onboarding:**
  - `{summary.overall_zero_pct:.4f}%` of all cells are `0.0`.
  - `{summary.clients_active_from_start}` clients have non-zero consumption at the very first timestamp, while `{summary.clients_with_leading_zeros}` clients begin with a continuous block of leading zeros before their first non-zero reading.
  - `{summary.clients_near_constant_iqr_zero}` client(s) have an interquartile range (`IQR`) of `0.0 kW` (driven by >75% zero readings).
- **Cross-Client Scale Differences:** Client mean demand spans from `{summary.client_mean_min_kw:.4f} kW` (minimum) to `{summary.client_mean_median_kw:.4f} kW` (median) up to `{summary.client_mean_max_kw:,.4f} kW` (maximum) — spanning multiple orders of magnitude.

### Yearly Portfolio Trajectory (Observed)
| Year | Mean Portfolio Total (kW) | Mean Active Clients (>0 kW per interval) |
| :--- | ---: | ---: |
{yearly_lines}

### Top 5 Clients by Mean Consumption
| Client ID | Mean (kW) | Median (kW) | Max (kW) | Zero % | First Non-Zero Timestamp |
| :--- | ---: | ---: | ---: | ---: | :--- |
{top_5_lines}

### Representative Client Autocorrelation Structure
{rep_lines}

## 2. Hypotheses Requiring Further Investigation (Not Confirmed Causes)

1. **Leading Zero Blocks Likely Represent Staggered Meter Onboarding (Not Zero Demand):**
   Many clients transition permanently from `0.0` to regular kW readings in 2012–2014. Because no metadata table accompanies `LD2011_2014.txt` specifying meter installation dates, we treat leading zero blocks as likely unmonitored/pre-connection periods rather than genuine zero demand, and we should restrict per-client modeling to each client's active window after its first non-zero observation (documented explicitly in preprocessing).
2. **Aggregate Portfolio Growth Reflects Client Additions as Much as Demand Growth:**
   Yearly mean portfolio demand rises alongside the average number of active clients, so aggregate forecasting without conditioning on active meter count would conflate onboarding with underlying load trends.
3. **Extreme High-Value Spikes or Sudden Mid-Series Zeros:**
   Sharp single-interval drops or surges may reflect meter resets, scheduled facility shutdowns, holiday schedules, or genuine load bursts. Without external facility logs or ground-truth maintenance records, **unusual observations are NOT labeled as confirmed faults or anomalies**.

## 3. Generated Figures
{fig_list}
"""
    report_path.write_text(content, encoding="utf-8")
    logger.info("Saved EDA report to %s", report_path)
