"""WattWise ML — Page 6: About, Methodology & Limitations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wattwise.data.download import DATASET_CITATION, DATASET_LICENSE, UCI_DATASET_PAGE


def main() -> None:
    """Render the About & Limitations page."""
    st.set_page_config(page_title="About & Limitations — WattWise ML", page_icon="📘", layout="wide")
    st.title("📘 About WattWise ML & Known Limitations")

    st.markdown(
        f"""
        ### Problem Statement & Intended Use
        **WattWise ML** is an end-to-end research and educational prototype designed for facility managers,
        energy analysts, and ML engineers to explore historical electricity demand, forecast near-term consumption
        with uncertainty bounds, and triage unusual consumption patterns.

        ### Dataset Source & Attribution
        - **Primary Dataset:** UCI `ElectricityLoadDiagrams20112014` (370 clients, 15-minute resolution in kW, 2011–2014)
        - **Official Page:** {UCI_DATASET_PAGE}
        - **License:** {DATASET_LICENSE}
        - **Citation:** {DATASET_CITATION}

        ### Machine Learning Methods Used
        1. **4-Family Forecasting Comparison:**
           - *Baselines:* Persistence (`lag_1`) and Seasonal-Naive (`lag_96` 24h, `lag_672` 7d)
           - *Linear ML:* Standardized Ridge Regression
           - *Local Tree Ensembles:* LightGBM, XGBoost, Ridge+LightGBM Residual Hybrid, and Direct Multi-Horizon LightGBM
           - *Global Panel ML:* Causal scale-normalized LightGBM across observed clients (tested on both seen and unseen clients)
        2. **Uncertainty Quantification:** Validation-calibrated **Split Conformal**, **Conformalized Quantile Regression (CQR)**, and online **Adaptive Conformal Inference (ACI)**.
        3. **Anomaly Detection:** Context-aware **Hour × Day-Type Residual MAD Z-Score** and **Multivariate Isolation Forest** (including 1h/2h rolling volatility and flatline-streak features).
        4. **Explainability:** Exact `TreeExplainer` SHAP global, local, and Peak vs. Off-Peak regime attribution.

        ### Metric Definitions
        - **MAE (kW):** Average absolute error in kilowatts.
        - **RMSE (kW):** Root mean squared error (penalizes large misses more heavily).
        - **wMAPE (%):** Sum of absolute errors divided by sum of actuals (robust when individual intervals equal zero).
        - **MASE (vs. 24h Seasonal-Naive):** Ratio of model MAE to 24h Seasonal-Naive MAE (`< 1.0` beats naive).
        - **Winkler Score:** Combined interval evaluation balancing interval sharpness (width) and missed-coverage penalty.

        ### Known Limitations & Responsible Interpretation
        - **Research Prototype Only:** Not validated for live utility dispatch, billing, or automated hardware control.
        - **No Exogenous Weather or Occupancy Feeds:** The UCI dataset provides load measurements only; temperature, HVAC schedules, and occupancy are absent.
        - **Leading Zero Assumption:** 212 of 370 clients start with leading zeros (likely staggered meter onboarding); preprocessing trims pre-activation zeros per client.
        - **Temporal Dependence in Conformal Intervals:** Standard split conformal & CQR assume exchangeability; autocorrelation across 15-minute steps means empirical coverage can drift across seasons (tracked via ACI).
        - **Anomalies Do Not Prove Faults or Theft:** Flagged points indicate statistical deviation only. Synthetic injection benchmarks verify detector mechanics under controlled assumptions and do **not** guarantee real-world fault detection rates.
        - **SHAP ≠ Causation:** Feature attributions explain how the model computed its prediction, not the physical cause inside a building.
        """
    )


if __name__ == "__main__":
    main()
