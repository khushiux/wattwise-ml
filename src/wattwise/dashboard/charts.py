"""Reusable Plotly chart builders with consistent labels, units, and legends."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_consumption_timeseries(
    df: pd.DataFrame,
    client_id: str,
    resample_rule: str = "15min",
) -> go.Figure:
    """Plot consumption over time at 15-min, hourly, or daily resolution."""
    work = df[["timestamp", "consumption_kw"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    if resample_rule != "15min":
        work = (
            work.set_index("timestamp")
            .resample(resample_rule)["consumption_kw"]
            .mean()
            .reset_index()
        )
    fig = px.line(
        work,
        x="timestamp",
        y="consumption_kw",
        title=f"{client_id} — Historical Electricity Demand ({resample_rule} mean)",
        labels={"timestamp": "Timestamp", "consumption_kw": "Demand (kW)"},
    )
    fig.update_traces(line=dict(color="#1f77b4", width=1.4))
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20), hovermode="x unified")
    return fig


def plot_hourly_weekday_weekend_profile(df: pd.DataFrame, client_id: str) -> go.Figure:
    """Plot average consumption by hour of day split into Weekday vs. Weekend."""
    work = df.copy()
    ts = pd.to_datetime(work["timestamp"])
    work["hour"] = ts.dt.hour
    work["day_type"] = ts.dt.dayofweek.map(lambda d: "Weekend" if d >= 5 else "Weekday")
    agg = work.groupby(["hour", "day_type"], as_index=False)["consumption_kw"].mean()

    fig = px.line(
        agg,
        x="hour",
        y="consumption_kw",
        color="day_type",
        markers=True,
        title=f"{client_id} — Hourly Profile (Weekday vs. Weekend)",
        labels={"hour": "Hour of Day", "consumption_kw": "Mean Demand (kW)", "day_type": "Day Type"},
        color_discrete_map={"Weekday": "#1f77b4", "Weekend": "#ff7f0e"},
    )
    fig.update_xaxes(dtick=2)
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_dow_hour_heatmap(df: pd.DataFrame, client_id: str) -> go.Figure:
    """Plot Day-of-Week × Hour-of-Day average demand heatmap."""
    work = df.copy()
    ts = pd.to_datetime(work["timestamp"])
    work["hour"] = ts.dt.hour
    work["dow"] = ts.dt.dayofweek
    pivot = work.pivot_table(index="dow", columns="hour", values="consumption_kw", aggfunc="mean")
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot.index = [day_names[i] for i in pivot.index]

    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Viridis",
        title=f"{client_id} — Day-of-Week × Hour Heatmap (Mean kW)",
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Mean kW"},
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_backtest_with_intervals(
    bt_df: pd.DataFrame,
    client_id: str,
    model_name: str,
    interval_method: str,
) -> go.Figure:
    """Plot historical backtest observed vs. predicted kW with 90% prediction band."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bt_df["timestamp"],
            y=bt_df["upper_90_kw"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt_df["timestamp"],
            y=bt_df["lower_90_kw"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.22)",
            name=interval_method,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt_df["timestamp"],
            y=bt_df["observed_kw"],
            mode="lines",
            line=dict(color="#111111", width=1.6),
            name="Observed (kW)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt_df["timestamp"],
            y=bt_df["predicted_kw"],
            mode="lines",
            line=dict(color="#d62728", width=1.4, dash="dash"),
            name=f"Predicted ({model_name})",
        )
    )
    fig.update_layout(
        title=f"{client_id} — Historical Backtest (1-Step Ahead with 90% Uncertainty Band)",
        xaxis_title="Timestamp",
        yaxis_title="Consumption (kW)",
        height=430,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_future_recursive_rollout(
    history_tail: pd.DataFrame,
    rollout_df: pd.DataFrame,
    client_id: str,
    model_name: str,
) -> go.Figure:
    """Plot recent known history followed by recursive multi-step future forecast."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_tail["timestamp"],
            y=history_tail["consumption_kw"],
            mode="lines",
            line=dict(color="#111111", width=1.8),
            name="Observed History (kW)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rollout_df["timestamp"],
            y=rollout_df["predicted_kw"],
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#1f77b4", width=2.0),
            name=f"Recursive Future Forecast ({model_name})",
        )
    )
    origin_ts = pd.Timestamp(rollout_df["forecast_origin"].iloc[0])
    fig.add_vline(x=origin_ts, line_dash="dot", line_color="#555555")
    fig.update_layout(
        title=f"{client_id} — Recursive Multi-Step Forecast Beyond Last Observed Reading",
        xaxis_title="Timestamp (dashed line = forecast origin)",
        yaxis_title="Consumption (kW)",
        height=410,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_local_shap_waterfall(contributions: list[dict[str, float | str]]) -> go.Figure:
    """Plot horizontal bar breakdown of local SHAP feature impacts."""
    df = pd.DataFrame(contributions).sort_values("abs_shap", ascending=True)
    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in df["shap_value"]]
    labels = [f"{r['feature']} = {r['feature_value']:.2f}" for _, r in df.iterrows()]

    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=labels,
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Local SHAP Feature Contributions (Statistical Model Sensitivity)",
        xaxis_title="SHAP Value (kW shift from model baseline)",
        yaxis_title="Feature & Input Value",
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_anomaly_series(scored_df: pd.DataFrame, client_id: str, detector_label: str) -> go.Figure:
    """Plot observed vs. expected consumption with flagged unusual points highlighted."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scored_df["timestamp"],
            y=scored_df["expected_kw"],
            mode="lines",
            line=dict(color="#7f7f7f", width=1.2),
            name="Expected Baseline (kW)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=scored_df["timestamp"],
            y=scored_df["observed_kw"],
            mode="lines",
            line=dict(color="#1f77b4", width=1.4),
            name="Observed (kW)",
        )
    )
    flagged = scored_df[scored_df["is_anomaly"]]
    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["timestamp"],
                y=flagged["observed_kw"],
                mode="markers",
                marker=dict(color="#d62728", size=9, symbol="circle-open", line=dict(width=2)),
                name=f"Flagged ({len(flagged)})",
            )
        )
    fig.update_layout(
        title=f"{client_id} — Anomaly Monitor ({detector_label})",
        xaxis_title="Timestamp",
        yaxis_title="Consumption (kW)",
        height=430,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig
