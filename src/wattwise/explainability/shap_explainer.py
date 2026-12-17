"""SHAP global, local, and regime-level explanations for forecasting models."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

logger = logging.getLogger("wattwise.explainability.shap")

CAUSATION_DISCLAIMER = (
    "Feature attributions (SHAP values) measure how each input feature shifted this "
    "model's statistical prediction relative to its baseline; they do not establish "
    "physical causation or equipment behavior."
)


@dataclass(frozen=True)
class LocalShapExplanation:
    """Structured local explanation for a single forecast prediction."""

    base_value: float
    predicted_value: float
    contributions: list[dict[str, float | str]]
    narrative_summary: str
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize local explanation to JSON-compatible dictionary."""
        return asdict(self)


def _compute_shap_matrix(model_obj: Any, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Compute SHAP values and scalar base value for tree or linear pipeline models."""
    if hasattr(model_obj, "booster_") or model_obj.__class__.__name__ in {
        "LGBMRegressor",
        "XGBRegressor",
    }:
        explainer = shap.TreeExplainer(model_obj)
        shap_vals = np.asarray(explainer.shap_values(X), dtype=np.float64)
        exp_val = explainer.expected_value
        base_val = float(np.asarray(exp_val).reshape(-1)[0])
        return shap_vals, base_val

    if isinstance(model_obj, Pipeline) and "ridge" in model_obj.named_steps:
        scaler = model_obj.named_steps["scaler"]
        ridge = model_obj.named_steps["ridge"]
        X_scaled = scaler.transform(X)
        # Exact linear attribution around scaled mean (0 in z-space)
        shap_vals = X_scaled * ridge.coef_
        base_val = float(ridge.intercept_)
        return np.asarray(shap_vals, dtype=np.float64), base_val

    raise TypeError(
        f"SHAP explanation not supported for estimator type {type(model_obj).__name__}."
    )


def compute_global_shap_importance(
    model_obj: Any,
    X_sample: pd.DataFrame,
    top_n: int = 15,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Compute global mean(|SHAP|) importance ranking across a sample DataFrame."""
    if X_sample.empty:
        raise ValueError("Cannot compute SHAP importance on an empty sample.")
    shap_vals, base_val = _compute_shap_matrix(model_obj, X_sample)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": list(X_sample.columns),
                "mean_abs_shap": mean_abs,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return importance_df, shap_vals, base_val


def explain_single_prediction(
    model_obj: Any,
    X_row: pd.DataFrame,
    top_k: int = 6,
) -> LocalShapExplanation:
    """Compute local SHAP feature contributions and human-readable narrative for 1 row."""
    if len(X_row) != 1:
        raise ValueError("explain_single_prediction expects a 1-row DataFrame.")
    shap_vals, base_val = _compute_shap_matrix(model_obj, X_row)
    row_shap = shap_vals[0]
    row_vals = X_row.iloc[0]
    predicted_val = float(model_obj.predict(X_row)[0])

    items = []
    for col, s_val in zip(X_row.columns, row_shap):
        items.append(
            {
                "feature": str(col),
                "feature_value": round(float(row_vals[col]), 4),
                "shap_value": round(float(s_val), 4),
                "abs_shap": round(abs(float(s_val)), 4),
            }
        )
    items.sort(key=lambda d: d["abs_shap"], reverse=True)

    top_items = items[:top_k]
    drivers_text = ", ".join(
        f"{d['feature']}={d['feature_value']:.2f} ({d['shap_value']:+.2f})" for d in top_items[:3]
    )
    narrative = (
        f"Starting from model baseline {base_val:.2f}, the prediction moved to {predicted_val:.2f}. "
        f"Top statistical drivers: {drivers_text}."
    )

    return LocalShapExplanation(
        base_value=round(base_val, 4),
        predicted_value=round(predicted_val, 4),
        contributions=top_items,
        narrative_summary=narrative,
        disclaimer=CAUSATION_DISCLAIMER,
    )


def compute_regime_shap_comparison(
    model_obj: Any,
    X_sample: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Compare mean |SHAP| between daytime peak (09:00-18:00) and night off-peak (00:00-06:00)."""
    if "hour" not in X_sample.columns:
        raise KeyError("X_sample must include 'hour' column for regime SHAP comparison.")

    shap_vals, _ = _compute_shap_matrix(model_obj, X_sample)
    hours = X_sample["hour"].to_numpy()
    peak_mask = (hours >= 9) & (hours <= 18)
    offpeak_mask = hours <= 6

    if not peak_mask.any() or not offpeak_mask.any():
        raise ValueError("X_sample must include both peak (09-18) and off-peak (00-06) hours.")

    peak_mean = np.mean(np.abs(shap_vals[peak_mask]), axis=0)
    offpeak_mean = np.mean(np.abs(shap_vals[offpeak_mask]), axis=0)

    df = pd.DataFrame(
        {
            "feature": list(X_sample.columns),
            "peak_mean_abs_shap": peak_mean,
            "offpeak_mean_abs_shap": offpeak_mean,
            "overall_mean_abs_shap": np.mean(np.abs(shap_vals), axis=0),
        }
    )
    return df.sort_values("overall_mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def generate_shap_report_and_figures(
    model_obj: Any,
    X_sample: pd.DataFrame,
    figures_dir: Path,
    metrics_dir: Path,
    model_label: str = "local_lightgbm_MT_309",
) -> dict[str, Any]:
    """Generate global & regime SHAP charts and persist JSON explainability summary."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    global_df, _, base_val = compute_global_shap_importance(model_obj, X_sample, top_n=15)
    regime_df = compute_regime_shap_comparison(model_obj, X_sample, top_n=10)
    sample_local = explain_single_prediction(model_obj, X_sample.iloc[[0]])

    # Fig 13: Global SHAP Importance
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_df = global_df.sort_values("mean_abs_shap", ascending=True)
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#1f77b4")
    ax.set_title(f"{model_label}: Global SHAP Feature Importance (Mean |SHAP|)")
    ax.set_xlabel("Mean |SHAP Value| (kW impact)")
    fig.tight_layout()
    fig.savefig(figures_dir / "13_shap_global_importance.png", dpi=150)
    plt.close(fig)

    # Fig 14: Peak vs Off-Peak Regime SHAP Attribution
    fig, ax = plt.subplots(figsize=(10, 5.5))
    r_plot = regime_df.sort_values("overall_mean_abs_shap", ascending=True)
    y_pos = np.arange(len(r_plot))
    h = 0.38
    ax.barh(y_pos + h / 2, r_plot["peak_mean_abs_shap"], height=h, label="Daytime Peak (09–18h)", color="#d62728")
    ax.barh(y_pos - h / 2, r_plot["offpeak_mean_abs_shap"], height=h, label="Night Off-Peak (00–06h)", color="#2ca02c")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(r_plot["feature"])
    ax.set_title(f"{model_label}: Feature Attribution Shift (Peak vs. Off-Peak Hours)")
    ax.set_xlabel("Mean |SHAP Value| (kW impact)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "14_shap_regime_comparison.png", dpi=150)
    plt.close(fig)

    payload = {
        "model_label": model_label,
        "sample_size": int(len(X_sample)),
        "base_value": round(base_val, 4),
        "global_importance": global_df.to_dict(orient="records"),
        "regime_comparison": regime_df.to_dict(orient="records"),
        "sample_local_explanation": sample_local.to_dict(),
        "disclaimer": CAUSATION_DISCLAIMER,
    }
    out_path = metrics_dir / "shap_summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved SHAP explainability summary to %s", out_path)
    return payload
