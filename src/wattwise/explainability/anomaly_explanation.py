"""Structured, evidence-based explanations for flagged consumption anomalies."""

from __future__ import annotations

import pandas as pd


def build_anomaly_alert_table(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Format flagged anomaly rows with contextual reasons without claiming physical causes."""
    if scored_df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "detector",
                "observed_kw",
                "expected_kw",
                "residual_kw",
                "anomaly_score",
                "threshold",
                "severity_ratio",
                "explanation",
            ]
        )

    flagged = scored_df[scored_df["is_anomaly"]].copy()
    if flagged.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "detector",
                "observed_kw",
                "expected_kw",
                "residual_kw",
                "anomaly_score",
                "threshold",
                "severity_ratio",
                "explanation",
            ]
        )

    reasons: list[str] = []
    for _, row in flagged.iterrows():
        obs = float(row["observed_kw"])
        exp = float(row["expected_kw"])
        res = float(row["residual_kw"])
        score = float(row["anomaly_score"])
        thresh = float(row["threshold"]) if float(row["threshold"]) != 0.0 else 1e-6
        detector = str(row["detector"])
        direction = "above" if res >= 0 else "below"
        ts = pd.Timestamp(row["timestamp"])
        day_type = "weekend" if ts.dayofweek >= 5 else "weekday"

        if detector == "residual_mad":
            scale = float(row.get("context_scale_kw", 0.0))
            reasons.append(
                f"Observed {obs:.2f} kW is {abs(res):.2f} kW {direction} expected {exp:.2f} kW "
                f"(robust score {score:.2f} >= threshold {thresh:.2f} for {day_type} hour {ts.hour:02d}:00, "
                f"context MAD scale {scale:.2f} kW). Statistical deviation only; requires investigation."
            )
        else:
            roll_std = float(row.get("rolling_std_1h", 0.0))
            extra = (
                " Very low 1h rolling volatility suggests a possible flat/constant sequence."
                if roll_std < 1e-3 and obs > 0
                else ""
            )
            reasons.append(
                f"Multivariate context unusualness score {score:.3f} >= threshold {thresh:.3f} "
                f"(observed {obs:.2f} kW vs expected {exp:.2f} kW, residual {res:+.2f} kW, "
                f"1h rolling std {roll_std:.2f} kW).{extra} Indicates statistical unusualness, not a confirmed fault."
            )

    flagged["severity_ratio"] = (
        flagged["anomaly_score"] / flagged["threshold"].replace(0.0, 1.0)
    ).round(3)
    flagged["explanation"] = reasons

    cols = [
        "timestamp",
        "detector",
        "observed_kw",
        "expected_kw",
        "residual_kw",
        "anomaly_score",
        "threshold",
        "severity_ratio",
        "explanation",
    ]
    return flagged[cols].sort_values("timestamp", ascending=False).reset_index(drop=True)
