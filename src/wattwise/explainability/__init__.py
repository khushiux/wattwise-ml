"""Explainable AI modules for forecasting (SHAP) and anomaly alert interpretation."""

from wattwise.explainability.anomaly_explanation import build_anomaly_alert_table
from wattwise.explainability.shap_explainer import (
    CAUSATION_DISCLAIMER,
    LocalShapExplanation,
    compute_global_shap_importance,
    compute_regime_shap_comparison,
    explain_single_prediction,
    generate_shap_report_and_figures,
)

__all__ = [
    "CAUSATION_DISCLAIMER",
    "LocalShapExplanation",
    "build_anomaly_alert_table",
    "compute_global_shap_importance",
    "compute_regime_shap_comparison",
    "explain_single_prediction",
    "generate_shap_report_and_figures",
]
