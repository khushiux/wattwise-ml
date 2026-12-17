"""Generate publication-quality system architecture and leakage-safe pipeline diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0f172a",
    fontsize_title: float = 10.0,
    fontsize_sub: float = 8.3,
) -> None:
    """Draw a rounded card with exact outer bounds (pad=0) and centered text."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.68,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=fontsize_sub,
        color="#334155",
        linespacing=1.3,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    rad: float = 0.0,
) -> None:
    """Draw a visible directional arrow above layer cards."""
    connectionstyle = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.35",
            color=color,
            lw=1.7,
            shrinkA=1,
            shrinkB=1,
            connectionstyle=connectionstyle,
        ),
        zorder=5,
    )


def generate_system_architecture_diagram(output_path: Path) -> Path:
    """Render full WattWise ML modular architecture diagram to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.5, 10.2), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Header
    ax.text(
        0.5, 0.968,
        "WattWise ML — End-to-End System Architecture",
        ha="center", va="center", fontsize=16.5, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.938,
        "UCI Ingestion  ->  Leakage-Safe Feature Pipeline  ->  4-Family Forecasting, CQR, Anomaly & SHAP  ->  Streamlit UI & FastAPI",
        ha="center", va="center", fontsize=10, color="#475569",
    )

    # Layer 1: Data Acquisition, Validation & EDA
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.025, 0.745), 0.95, 0.165,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.3, zorder=1
        )
    )
    ax.text(0.04, 0.891, "1. DATA ACQUISITION, VALIDATION & EDA LAYER", fontsize=9.2, fontweight="bold", color="#1d4ed8", zorder=6, bbox=dict(boxstyle="round,pad=0.15", facecolor="#eff6ff", edgecolor="none"))

    _draw_box(ax, 0.04, 0.765, 0.205, 0.105, "UCI Dataset (ID 321)", "LD2011_2014.txt (678 MB)\n370 clients x 140,256 (15m kW)", "#ffffff", "#3b82f6")
    _draw_box(ax, 0.278, 0.765, 0.21, 0.105, "download.py & loader.py", "SHA-256 check, zip-slip guard\n';' delimiter & ',' decimal parser", "#ffffff", "#3b82f6")
    _draw_box(ax, 0.521, 0.765, 0.21, 0.105, "validation.py", "Monotonic, gap, NaN & zero audit\ndata_validation_report.json", "#ffffff", "#3b82f6")
    _draw_box(ax, 0.764, 0.765, 0.195, 0.105, "eda.py & run_eda.py", "370-client summary, ACF\n6 diagnostic EDA figures", "#ffffff", "#3b82f6")

    _draw_arrow(ax, 0.245, 0.818, 0.278, 0.818, color="#2563eb")
    _draw_arrow(ax, 0.488, 0.818, 0.521, 0.818, color="#2563eb")
    _draw_arrow(ax, 0.731, 0.818, 0.764, 0.818, color="#2563eb")

    # Layer 2: Preprocessing & Feature Store
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.025, 0.545), 0.95, 0.165,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=1.3, zorder=1
        )
    )
    ax.text(0.04, 0.691, "2. LEAKAGE-SAFE PREPROCESSING & FEATURE ENGINEERING", fontsize=9.2, fontweight="bold", color="#047857", zorder=6, bbox=dict(boxstyle="round,pad=0.15", facecolor="#ecfdf5", edgecolor="none"))

    _draw_box(ax, 0.04, 0.565, 0.28, 0.105, "preprocessing.py", "Trim 212 leading-zero blocks\nRegular 15m grid, 70/15/15 split", "#ffffff", "#10b981")
    _draw_box(ax, 0.36, 0.565, 0.28, 0.105, "Parquet Cohort Cache", "data/processed/panel_cohort.parquet\n21 stratified clients (2.65M rows)", "#ffffff", "#10b981")
    _draw_box(ax, 0.68, 0.565, 0.279, 0.105, "features.py", "Cyclical sin/cos, EU DST flag\nShifted lags (1..672) & rolling/EWMA", "#ffffff", "#10b981")

    _draw_arrow(ax, 0.383, 0.765, 0.18, 0.67, color="#059669")
    _draw_arrow(ax, 0.32, 0.618, 0.36, 0.618, color="#059669")
    _draw_arrow(ax, 0.64, 0.618, 0.68, 0.618, color="#059669")

    # Layer 3: Modeling, Uncertainty, Anomaly & Explainability
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.025, 0.315), 0.95, 0.195,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor="#fff7ed", edgecolor="#fdba74", linewidth=1.3, zorder=1
        )
    )
    ax.text(0.04, 0.491, "3. MODELING, CONFORMAL UNCERTAINTY, ANOMALY & EXPLAINABILITY ENGINES", fontsize=9.2, fontweight="bold", color="#c2410c", zorder=6, bbox=dict(boxstyle="round,pad=0.15", facecolor="#fff7ed", edgecolor="none"))

    _draw_box(ax, 0.04, 0.335, 0.215, 0.135, "Forecasting Suite", "baselines.py + train.py\nRidge, LGBM, XGBoost,\nRidge+LGBM, Direct & Panel", "#ffffff", "#f97316")
    _draw_box(ax, 0.278, 0.335, 0.215, 0.135, "Uncertainty (PI)", "uncertainty.py\nSplit Conformal, CQR Quantiles,\nOnline ACI (90% Coverage)", "#ffffff", "#f97316")
    _draw_box(ax, 0.516, 0.335, 0.222, 0.135, "Anomaly Detection", "residual_detector & isolation_forest\nHour x Day-Type MAD Z-Score,\niForest + 4-Scenario Benchmark", "#ffffff", "#f97316")
    _draw_box(ax, 0.761, 0.335, 0.198, 0.135, "Explainability", "shap_explainer.py\nTreeSHAP Global, Local\n& Peak/Off-Peak Attribution", "#ffffff", "#f97316")

    # Clean vertical/routed connectors from features.py down to Layer 3 engines
    _draw_arrow(ax, 0.82, 0.565, 0.86, 0.47, color="#ea580c")
    _draw_arrow(ax, 0.80, 0.565, 0.625, 0.47, color="#ea580c")
    _draw_arrow(ax, 0.77, 0.565, 0.385, 0.47, color="#ea580c")
    _draw_arrow(ax, 0.74, 0.565, 0.148, 0.47, color="#ea580c")
    _draw_arrow(ax, 0.255, 0.402, 0.278, 0.402, color="#ea580c")
    _draw_arrow(ax, 0.493, 0.402, 0.516, 0.402, color="#ea580c")

    # Layer 4: Artifact Registry, Serving & QA
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.025, 0.03), 0.95, 0.25,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor="#f5f3ff", edgecolor="#c4b5fd", linewidth=1.3, zorder=1
        )
    )
    ax.text(0.04, 0.262, "4. VERIFIED ARTIFACT REGISTRY, SERVING & QUALITY ASSURANCE", fontsize=9.2, fontweight="bold", color="#6d28d9", zorder=6, bbox=dict(boxstyle="round,pad=0.15", facecolor="#f5f3ff", edgecolor="none"))

    _draw_box(ax, 0.04, 0.135, 0.27, 0.105, "models/ & reports/metrics/", "13 .joblib models + SHA-256 JSON\nFeature schema validation on load", "#ffffff", "#8b5cf6")
    _draw_box(ax, 0.35, 0.135, 0.30, 0.105, "Streamlit + Plotly Dashboard", "app.py + pages/1..5_*.py (:8501)\nExplorer, Forecast, Anomalies, Eval", "#ffffff", "#8b5cf6")
    _draw_box(ax, 0.69, 0.135, 0.269, 0.105, "FastAPI Service (Optional)", "src/wattwise/api.py (:8000)\n/health, /clients, /forecast, /anomaly", "#ffffff", "#8b5cf6")

    _draw_box(ax, 0.04, 0.048, 0.445, 0.068, "config.py + logging_config.py + .env", "Portable path resolution, structured logs, zero hardcoded secrets", "#ede9fe", "#7c3aed", fontsize_title=9.5, fontsize_sub=8.0)
    _draw_box(ax, 0.515, 0.048, 0.444, 0.068, "Automated Pytest Suite (41/41 Passing) & Docker", "Leakage tests, AppTest UI checks, FastAPI TestClient, Dockerfile", "#ede9fe", "#7c3aed", fontsize_title=9.5, fontsize_sub=8.0)

    _draw_arrow(ax, 0.148, 0.335, 0.148, 0.24, color="#7c3aed")
    _draw_arrow(ax, 0.385, 0.335, 0.20, 0.24, color="#7c3aed")
    _draw_arrow(ax, 0.625, 0.335, 0.25, 0.24, color="#7c3aed")
    _draw_arrow(ax, 0.31, 0.188, 0.35, 0.188, color="#7c3aed")
    _draw_arrow(ax, 0.31, 0.145, 0.69, 0.145, color="#7c3aed", rad=0.10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_ml_pipeline_flow_diagram(output_path: Path) -> Path:
    """Render chronological splitting, zero-leakage & calibration flow diagram to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 7.8), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    ax.text(
        0.5, 0.955,
        "WattWise ML — Chronological Split, Zero-Leakage & Calibration Protocol",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.916,
        "Strict Temporal Isolation: Validation calibrates CQR & Anomaly thresholds; Held-out Test stays untouched until final evaluation",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    _draw_box(
        ax, 0.03, 0.725, 0.50, 0.14,
        "TRAINING SPLIT (70% | MT_309: 97,708 rows | 2011-01-08 to 2013-10-21)",
        "Fits: Ridge, Local LightGBM, Local XGBoost, Ridge+LGBM, Direct Horizons, CQR Quantile Trees\nGlobal Panel LightGBM trained across 18 observed clients normalized by past-7d roll_mean_672",
        "#dbeafe", "#2563eb", fontsize_title=9.6, fontsize_sub=8.1,
    )
    _draw_box(
        ax, 0.55, 0.725, 0.215, 0.14,
        "VALIDATION (15% | 20,938 rows)",
        "2013-10-21 to 2014-05-27\nEarly stopping & model selection\nCalibrates CQR q_hat & MAD/iForest",
        "#fef3c7", "#d97706", fontsize_title=9.6, fontsize_sub=8.1,
    )
    _draw_box(
        ax, 0.785, 0.725, 0.185, 0.14,
        "HELD-OUT TEST (15%)",
        "2014-05-27 to 2015-01-01\n20,938 rows + 3 Unseen Clients\nFinal metrics & ACI stream only",
        "#dcfce7", "#16a34a", fontsize_title=9.6, fontsize_sub=8.1,
    )

    _draw_box(
        ax, 0.03, 0.465, 0.455, 0.195,
        "Feature-Level Zero-Leakage Guarantee",
        "At prediction origin for timestamp t:\n"
        "• Lags: strictly >= 1 step prior (lag_1, lag_4, lag_96, lag_672)\n"
        "• Rolling & EWMA: shift(1).rolling(...) grouped by client_id\n"
        "• Panel Scale: max(roll_mean_672, 0.1) using t-672..t-1 only\n"
        "• Verified by adversarial future-perturbation pytest checks",
        "#ffffff", "#0f766e", fontsize_title=10.2, fontsize_sub=8.4,
    )

    _draw_box(
        ax, 0.515, 0.465, 0.455, 0.195,
        "Honest Multi-Step Forecasting Separation",
        "• Mode A (1-Step Backtest): predicts y_t from known y_{<=t-1} + CQR 90% PI\n"
        "• Mode B (Recursive Future Rollout): feeds y_hat_{t+k} back for t+k+1\n"
        "• Mode C (Direct Multi-Horizon): dedicated models for h in {4, 24, 48, 96}\n"
        "  using lags anchored at origin + known future calendar features",
        "#ffffff", "#7c3aed", fontsize_title=10.2, fontsize_sub=8.4,
    )

    _draw_box(
        ax, 0.03, 0.135, 0.455, 0.26,
        "Uncertainty & Explainability Track",
        "• Split Conformal: validation |residual| quantile (90.33% test coverage)\n"
        "• CQR (Heteroscedastic): LightGBM 5th/95th + val q_hat=4.06 kW\n"
        "  -> Best Winkler Score (72.04), adapts width by hour of day\n"
        "• ACI Online: updates alpha_t sequentially -> 89.98% test coverage\n"
        "• SHAP TreeExplainer: global, local waterfall & Peak/Off-Peak shift",
        "#ffffff", "#ea580c", fontsize_title=10.2, fontsize_sub=8.4,
    )

    _draw_box(
        ax, 0.515, 0.135, 0.455, 0.26,
        "Anomaly Detection & Synthetic Benchmark Track",
        "• Context Residual MAD: Hour x Weekday/Weekend robust Z-score\n"
        "• Multivariate iForest: residual, rolling_std_1h/2h, zero_change_streak\n"
        "• Seeded 4-Scenario Synthetic Benchmark (spike, drop, shift, flatline)\n"
        "  keeps clean vs. injected rows separate; never treated as fault truth\n"
        "• Real unlabeled test alerts (0.80% MAD, 1.07% iForest) require review",
        "#ffffff", "#dc2626", fontsize_title=10.2, fontsize_sub=8.4,
    )

    ax.text(
        0.5, 0.055,
        "No Random Shuffling  |  No Future-to-Past Imputation  |  Test Labels Never Used for Tuning or Thresholds",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1e293b",
    )

    _draw_arrow(ax, 0.28, 0.725, 0.255, 0.66, color="#2563eb")
    _draw_arrow(ax, 0.658, 0.725, 0.658, 0.66, color="#d97706")
    _draw_arrow(ax, 0.878, 0.725, 0.84, 0.66, color="#16a34a")
    _draw_arrow(ax, 0.255, 0.465, 0.255, 0.395, color="#475569")
    _draw_arrow(ax, 0.742, 0.465, 0.742, 0.395, color="#475569")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> int:
    """Generate both architecture diagrams under docs/assets/."""
    project_root = Path(__file__).resolve().parents[1]
    assets_dir = project_root / "docs" / "assets"
    p1 = generate_system_architecture_diagram(assets_dir / "architecture_diagram.png")
    p2 = generate_ml_pipeline_flow_diagram(assets_dir / "ml_pipeline_flow.png")
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
