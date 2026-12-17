"""Controlled synthetic anomaly injection and reproducible detector evaluation."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from wattwise.anomaly.isolation_forest import ContextIsolationForestDetector
from wattwise.anomaly.residual_detector import ContextResidualMADDetector

logger = logging.getLogger("wattwise.anomaly.evaluation")


@dataclass(frozen=True)
class AnomalyBenchmarkMetrics:
    """Point-level and scenario-level evaluation metrics on synthetic anomalies."""

    detector: str
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    flagged_count: int
    injected_count: int
    scenario_recall: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics cleanly."""
        return asdict(self)


def inject_synthetic_anomalies(
    timestamps: pd.Series | pd.DatetimeIndex,
    clean_observed_kw: np.ndarray,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject 4 controlled, clearly labeled synthetic anomaly scenarios into held-out data.

    Scenarios:
    1. ``spike``: sudden isolated high-consumption surges
    2. ``drop``: sudden sharp consumption drops
    3. ``persistent_shift``: sustained elevated consumption block (16 steps = 4 hours)
    4. ``flatline``: frozen constant meter reading block (16 steps = 4 hours)

    Original observations remain untouched in ``clean_observed_kw``.
    """
    rng = np.random.default_rng(seed)
    ts = pd.to_datetime(timestamps)
    clean = np.asarray(clean_observed_kw, dtype=np.float64)
    n = len(clean)
    if n < 400:
        raise ValueError("Need at least 400 observations to inject separated synthetic scenarios.")

    injected = clean.copy()
    labels = np.zeros(n, dtype=bool)
    scenarios = np.array(["normal"] * n, dtype=object)

    series_std = max(float(np.std(clean)), 1.0)
    margin = 40
    usable = np.arange(margin, n - margin)

    # Place 6 spikes & 6 drops with spacing
    point_locs = rng.choice(usable, size=12, replace=False)
    for idx in point_locs[:6]:
        if labels[idx]:
            continue
        injected[idx] = clean[idx] + rng.uniform(4.0, 6.0) * series_std
        labels[idx] = True
        scenarios[idx] = "spike"

    for idx in point_locs[6:]:
        if labels[idx]:
            continue
        injected[idx] = max(0.0, clean[idx] * 0.05)
        labels[idx] = True
        scenarios[idx] = "drop"

    # Place 2 persistent elevated shifts (16 steps each) in separate quarters
    for frac in (0.30, 0.72):
        start = int(n * frac)
        end = min(n - 5, start + 16)
        if not labels[start:end].any():
            injected[start:end] = clean[start:end] + 3.0 * series_std
            labels[start:end] = True
            scenarios[start:end] = "persistent_shift"

    # Place 2 abnormally flat/frozen blocks (16 steps each)
    for frac in (0.15, 0.52):
        start = int(n * frac)
        end = min(n - 5, start + 16)
        if not labels[start:end].any():
            frozen_val = float(clean[start])
            injected[start:end] = frozen_val
            labels[start:end] = True
            scenarios[start:end] = "flatline"

    return pd.DataFrame(
        {
            "timestamp": ts.to_numpy(),
            "clean_observed_kw": clean,
            "injected_observed_kw": injected,
            "is_injected_anomaly": labels,
            "scenario_type": scenarios,
        }
    )


def evaluate_binary_detections(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scenarios: np.ndarray,
    detector_name: str,
) -> AnomalyBenchmarkMetrics:
    """Compute precision, recall, F1, FPR, and per-scenario recall."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    precision, recall, f1, _ = precision_recall_fscore_support(
        yt, yp, average="binary", zero_division=0
    )

    negatives = ~yt
    fp = int((yp & negatives).sum())
    tn = int((~yp & negatives).sum())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    scenario_recall: dict[str, float] = {}
    for scen in ("spike", "drop", "persistent_shift", "flatline"):
        mask = scenarios == scen
        if mask.any():
            scenario_recall[scen] = round(float(yp[mask].mean()), 4)

    return AnomalyBenchmarkMetrics(
        detector=detector_name,
        precision=round(float(precision), 4),
        recall=round(float(recall), 4),
        f1_score=round(float(f1), 4),
        false_positive_rate=round(fpr, 4),
        flagged_count=int(yp.sum()),
        injected_count=int(yt.sum()),
        scenario_recall=scenario_recall,
    )


def run_anomaly_benchmark_and_save(
    val_df: pd.DataFrame,
    val_expected_kw: np.ndarray,
    test_df: pd.DataFrame,
    test_expected_kw: np.ndarray,
    models_dir: Path,
    figures_dir: Path,
    metrics_dir: Path,
    primary_client: str = "MT_309",
    z_threshold: float = 3.5,
    contamination: float = 0.01,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Fit anomaly detectors on validation data, evaluate on synthetic test & real test."""
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit both detectors strictly on clean validation data (never test labels!)
    mad_detector = ContextResidualMADDetector(z_threshold=z_threshold).fit(
        timestamps=val_df["timestamp"],
        observed_kw=val_df["consumption_kw"].to_numpy(dtype=np.float64),
        expected_kw=val_expected_kw,
    )
    iforest_detector = ContextIsolationForestDetector(
        contamination=contamination, random_seed=random_seed
    ).fit(
        timestamps=val_df["timestamp"],
        observed_kw=val_df["consumption_kw"].to_numpy(dtype=np.float64),
        expected_kw=val_expected_kw,
    )

    joblib.dump(mad_detector, models_dir / f"anomaly_residual_mad_{primary_client}.joblib")
    joblib.dump(iforest_detector, models_dir / f"anomaly_iforest_{primary_client}.joblib")

    # 2. Controlled synthetic evaluation on held-out test segment (clearly labeled synthetic!)
    synth_df = inject_synthetic_anomalies(
        timestamps=test_df["timestamp"],
        clean_observed_kw=test_df["consumption_kw"].to_numpy(dtype=np.float64),
        seed=random_seed,
    )
    synth_obs = synth_df["injected_observed_kw"].to_numpy(dtype=np.float64)
    y_true_synth = synth_df["is_injected_anomaly"].to_numpy(dtype=bool)
    scenarios = synth_df["scenario_type"].to_numpy()

    mad_synth = mad_detector.score(test_df["timestamp"], synth_obs, test_expected_kw)
    if_synth = iforest_detector.score(test_df["timestamp"], synth_obs, test_expected_kw)
    union_pred = mad_synth["is_anomaly"].to_numpy() | if_synth["is_anomaly"].to_numpy()

    mad_metrics = evaluate_binary_detections(
        y_true_synth, mad_synth["is_anomaly"].to_numpy(), scenarios, "residual_mad"
    )
    if_metrics = evaluate_binary_detections(
        y_true_synth, if_synth["is_anomaly"].to_numpy(), scenarios, "isolation_forest"
    )
    union_metrics = evaluate_binary_detections(
        y_true_synth, union_pred, scenarios, "union_mad_or_iforest"
    )

    # 3. Unlabeled real-test monitoring summary (reports flag rate only, never claims fault cause)
    real_obs = test_df["consumption_kw"].to_numpy(dtype=np.float64)
    mad_real = mad_detector.score(test_df["timestamp"], real_obs, test_expected_kw)
    if_real = iforest_detector.score(test_df["timestamp"], real_obs, test_expected_kw)

    # 4. Save visualizations
    _plot_anomaly_figures(
        synth_df=synth_df,
        mad_synth=mad_synth,
        if_synth=if_synth,
        real_mad=mad_real,
        figures_dir=figures_dir,
        primary_client=primary_client,
    )

    report = {
        "primary_client": primary_client,
        "configuration": {
            "residual_mad_z_threshold": z_threshold,
            "isolation_forest_contamination": contamination,
            "random_seed": random_seed,
            "fit_split": "validation (uncontaminated by test observations)",
        },
        "synthetic_benchmark_disclaimer": (
            "Synthetic anomalies were injected with a fixed random seed for controlled "
            "evaluation. Performance on injected scenarios does NOT establish equivalent "
            "accuracy on real-world equipment faults or electricity theft."
        ),
        "synthetic_benchmark": {
            "residual_mad": mad_metrics.to_dict(),
            "isolation_forest": if_metrics.to_dict(),
            "union_mad_or_iforest": union_metrics.to_dict(),
        },
        "real_held_out_test_monitoring": {
            "n_observations": int(len(test_df)),
            "residual_mad_flagged_count": int(mad_real["is_anomaly"].sum()),
            "residual_mad_flagged_pct": round(float(mad_real["is_anomaly"].mean() * 100.0), 3),
            "isolation_forest_flagged_count": int(if_real["is_anomaly"].sum()),
            "isolation_forest_flagged_pct": round(float(if_real["is_anomaly"].mean() * 100.0), 3),
            "note": "Flagged observations indicate statistical unusualness requiring domain investigation.",
        },
    }
    out_json = metrics_dir / "anomaly_evaluation_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved anomaly evaluation report to %s", out_json)
    return report


def _plot_anomaly_figures(
    synth_df: pd.DataFrame,
    mad_synth: pd.DataFrame,
    if_synth: pd.DataFrame,
    real_mad: pd.DataFrame,
    figures_dir: Path,
    primary_client: str,
) -> None:
    """Save synthetic benchmark detection chart and real-test alert visualization."""
    # Fig 11: Synthetic Injection Benchmark (zoomed window covering flatline & shift)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(
        synth_df["timestamp"],
        synth_df["injected_observed_kw"],
        color="#4c72b0",
        linewidth=0.8,
        label="Injected Test Series (Synthetic)",
    )
    inj_mask = synth_df["is_injected_anomaly"]
    ax.scatter(
        synth_df.loc[inj_mask, "timestamp"],
        synth_df.loc[inj_mask, "injected_observed_kw"],
        color="#2ca02c",
        s=36,
        label="Injected Ground Truth (Synthetic)",
        zorder=4,
    )
    mad_mask = mad_synth["is_anomaly"]
    ax.scatter(
        synth_df.loc[mad_mask, "timestamp"],
        synth_df.loc[mad_mask, "injected_observed_kw"],
        facecolors="none",
        edgecolors="#d62728",
        s=65,
        linewidths=1.2,
        label="Residual MAD Flag",
        zorder=5,
    )
    if_mask = if_synth["is_anomaly"]
    ax.scatter(
        synth_df.loc[if_mask, "timestamp"],
        synth_df.loc[if_mask, "injected_observed_kw"],
        marker="x",
        color="#ff7f0e",
        s=45,
        label="Isolation Forest Flag",
        zorder=6,
    )
    ax.set_title(f"{primary_client}: Controlled Synthetic Anomaly Injection Benchmark")
    ax.set_ylabel("Consumption (kW)")
    ax.set_xlabel("Timestamp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "11_anomaly_detection_benchmark.png", dpi=150)
    plt.close(fig)

    # Fig 12: Real Held-Out Test Monitoring Alerts (unlabeled)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(real_mad["timestamp"], real_mad["observed_kw"], color="#1f77b4", linewidth=0.7, label="Observed (kW)")
    ax.plot(real_mad["timestamp"], real_mad["expected_kw"], color="#7f7f7f", linewidth=0.7, alpha=0.8, label="Expected (kW)")
    flagged = real_mad["is_anomaly"]
    ax.scatter(
        real_mad.loc[flagged, "timestamp"],
        real_mad.loc[flagged, "observed_kw"],
        color="#d62728",
        s=28,
        label="Context MAD Flag (Unverified)",
        zorder=5,
    )
    ax.set_title(f"{primary_client}: Held-Out Test Residual MAD Unusual-Reading Flags")
    ax.set_ylabel("Consumption (kW)")
    ax.set_xlabel("Timestamp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "12_anomaly_real_test_monitor.png", dpi=150)
    plt.close(fig)
