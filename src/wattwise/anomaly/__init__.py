"""Context-aware anomaly detection modules and synthetic evaluation."""

from wattwise.anomaly.evaluation import (
    AnomalyBenchmarkMetrics,
    evaluate_binary_detections,
    inject_synthetic_anomalies,
    run_anomaly_benchmark_and_save,
)
from wattwise.anomaly.isolation_forest import ContextIsolationForestDetector
from wattwise.anomaly.residual_detector import ContextResidualMADDetector

__all__ = [
    "AnomalyBenchmarkMetrics",
    "ContextIsolationForestDetector",
    "ContextResidualMADDetector",
    "evaluate_binary_detections",
    "inject_synthetic_anomalies",
    "run_anomaly_benchmark_and_save",
]
