# WattWise ML

**Explainable Electricity Demand Forecasting and Anomaly Detection Platform**

WattWise ML is an end-to-end, modular machine learning system that analyzes historical smart-meter electricity consumption, forecasts upcoming demand across multiple horizons, estimates calibrated prediction uncertainty, flags statistically unusual consumption patterns, and explains predictions through an interactive **Streamlit + Plotly** dashboard and an optional **FastAPI** service.

> **Responsible Use Notice:** WattWise ML is a research and educational prototype built on historical benchmark data. It is **not** validated for live energy grid operations, billing, electricity theft detection, or automatic hardware fault diagnosis.

---

## 1. Problem Statement & Intended Users

- **Problem:** Facility managers and energy analysts need accurate short-term electricity load forecasts, honest uncertainty intervals (wider during volatile daytime peaks, tighter overnight), and context-aware anomaly alerts that distinguish genuinely unusual behavior from normal business-hour peaks.
- **Intended Users:** Facility energy analysts, sustainability/operations engineers, and ML learners studying leakage-free time-series engineering.

---

## 2. Key Features

- **Verified Data Acquisition & Quality Auditing:** Streams the official UCI dataset archive with zip-slip protection, SHA-256 checksums, decimal-comma detection, and JSON validation reporting.
- **Automated EDA & Cohort Preprocessing:** Inspects all `370` clients (`140,256` 15-min rows), trims pre-onboarding leading zero blocks per client, preserves genuine mid-series zeros, and caches a `21`-client stratified Parquet cohort (`2,646,374` rows).
- **Leakage-Safe Feature Engineering:** Cyclical `sin/cos` time encodings, EU DST transition flags, strictly lagged consumption (`1..672`), shifted rolling statistics, shifted EWMA, and client-isolated grouping verified by adversarial perturbation tests.
- **4-Family Forecasting Suite:** Compares Naive Baselines (`Persistence`, `Seasonal-Naive 24h & 7d`), Linear ML (`Ridge`), Local Tree Ensembles (`LightGBM`, `XGBoost`, `Ridge+LightGBM Hybrid`, `Direct Multi-Horizon LightGBM`), and a **Global Multi-Client Panel LightGBM** with causal past-7-day scale normalization (supporting zero-shot generalization to unseen clients).
- **Validated Uncertainty Quantification:** Evaluates **Split Conformal**, heteroscedastic **Conformalized Quantile Regression (CQR)**, and online **Adaptive Conformal Inference (ACI)**.
- **Context-Aware Anomaly Detection:** Hour × Day-Type **Robust Residual MAD Z-Score** and **Multivariate Isolation Forest** (with 1h/2h rolling std and causal flatline-streak features), benchmarked on a seeded 4-scenario synthetic injection suite.
- **SHAP Explainability & 6-Page Dashboard:** Global, Peak-vs-Off-Peak, and per-timestamp local SHAP explanations plus an interactive Streamlit + Plotly UI (`Overview`, `Data Explorer`, `Forecasting`, `Anomaly Monitor`, `Model Evaluation`, `About & Limitations`) and optional FastAPI service.

---

## 3. System Architecture

See [docs/architecture.md](docs/architecture.md) for the full Mermaid system diagram and design rationale.

```text
wattwise-ml/
├── app.py                          # Streamlit Overview page
├── pages/                          # 5 additional Streamlit dashboard pages
├── src/wattwise/
│   ├── config.py                   # Portable configuration & env overrides
│   ├── api.py                      # Optional typed FastAPI service
│   ├── data/                       # download, loader, validation, eda, preprocessing, features
│   ├── forecasting/                # baselines, train, predict, uncertainty, evaluation
│   ├── anomaly/                    # residual_detector, isolation_forest, evaluation
│   ├── explainability/             # shap_explainer, anomaly_explanation
│   ├── dashboard/                  # helpers, Plotly charts
│   └── utils/                      # logging_config
├── scripts/                        # Reproducible CLI pipelines
├── tests/                          # 41 pytest unit, leakage, AppTest, API & integration tests
├── docs/                           # Architecture, data dictionary, model card, evaluation, interview script
├── data/                           # raw/ & processed/ (git-ignored)
├── models/                         # Serialized models & SHA-256 metadata (git-ignored)
├── reports/                        # EDA & evaluation figures/metrics
├── Dockerfile
└── docker-compose.yml
```

---

## 4. Dataset Source & Citation

- **Dataset:** UCI `ElectricityLoadDiagrams20112014` (ID `321`, `15-min` kW measurements for `370` clients from `2011-01-01` to `2015-01-01`).
- **Official Page:** https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Citation:** Trindade, A. (2015). *ElectricityLoadDiagrams20112014* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86

---

## 5. Technology Stack & Prerequisites

- **Language:** Python `3.11–3.13` (verified on **Python `3.13.7`**)
- **ML & Uncertainty:** `lightgbm`, `xgboost`, `scikit-learn`, `shap`, `scipy`, `numpy`, `pandas`, `pyarrow`
- **Dashboard & API:** `streamlit`, `plotly`, `matplotlib`, `seaborn`, `fastapi`, `uvicorn`, `httpx`
- **Testing & Config:** `pytest`, `python-dotenv`, `requests`, `joblib`

---

## 6. Installation & Environment Setup

```bash
cd wattwise-ml
```

### Windows (PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
```

### Windows (Command Prompt)
```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

---

## 7. Reproducible Pipeline Commands

```bash
# 1. Download and validate the official UCI dataset
python scripts/inspect_data.py --download --validate

# 2. Run 370-client exploratory data analysis and generate plots
python scripts/run_eda.py

# 3. Preprocess & cache the 21-client stratified cohort in data/processed/
python scripts/prepare_data.py

# 4. Train the 4-family forecasting suite (Baselines, Ridge, LGBM, XGBoost, Hybrid, Direct, Panel)
python scripts/train_forecaster.py

# 5. Calibrate Split Conformal, CQR, ACI uncertainty & run walk-forward backtests
python scripts/evaluate_models.py

# 6. Fit and benchmark context-aware Residual MAD & Isolation Forest anomaly detectors
python scripts/train_anomaly_detector.py

# 7. Compute global, local, and regime SHAP explainability artifacts
python scripts/run_explainability.py
```

---

## 8. Running the Dashboard, Optional API & Tests

```bash
# Launch the 6-page Streamlit dashboard
streamlit run app.py

# Optional: Launch the FastAPI inference service
uvicorn wattwise.api:app --host 127.0.0.1 --port 8000

# Run the complete automated test suite (41 tests)
pytest
```

### Docker (Provided, Not Runtime-Tested Locally)
Docker files ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [.dockerignore](.dockerignore)) mount `./data`, `./models`, `./reports`, and `./logs` without baking large datasets or secrets into the image:

```bash
docker compose up --build
```
*(Note: The Docker build and container startup were **not** tested in this environment because the local Windows Docker daemon was not running during development.)*

---

## 9. Observed Model Evaluation Results (`MT_309`, Held-Out Test)

Full evaluation tables, split dates, unseen-client results (`MT_026`, `MT_237`, `MT_334`), walk-forward backtests, CQR/ACI uncertainty metrics, and synthetic anomaly benchmarks are documented in [docs/evaluation.md](docs/evaluation.md):
- **Best 1-Step Model (by Validation RMSE):** `global_panel_lightgbm` — **Test MAE `12.005 kW`**, **RMSE `16.445 kW`**, **wMAPE `5.40%`**, **MASE `0.645`** (vs. 24h Seasonal-Naive MAE `18.627 kW`).
- **Unseen Client Zero-Shot (`global_panel_lightgbm`):** `MT_026` (`8.88%` wMAPE), `MT_237` (`3.83%` wMAPE), `MT_334` (`4.59%` wMAPE).
- **90% Prediction Intervals (Test):** `cqr_lgbm` achieved `93.62%` empirical coverage with the lowest Winkler score (`72.04`), while online `aci_online` achieved `89.98%` empirical coverage (`52.84 kW` avg width).
- **Generated Diagnostic Plots:** `14` saved figures in `reports/figures/` (all 6 Streamlit pages verified exception-free via `AppTest`; live browser screenshot capture not performed).

---

## 10. Known Limitations & Future Improvements

- **Known Limitations:** Research prototype only; no weather/occupancy covariates; 212/370 clients require pre-activation leading-zero trimming; conformal exchangeability is affected by 15-min autocorrelation; synthetic anomaly injections do not guarantee real-world fault detection; SHAP attributes statistical sensitivity rather than physical causation.
- **Future Improvements:** Incorporate exogenous weather & tariff calendars, test sequence-to-sequence models (e.g., Temporal Fusion Transformer / N-HiTS) alongside tree ensembles, and evaluate on facility logs with verified maintenance/outage labels.

---

## 11. Portfolio Documentation

- [System Architecture & Visual Diagrams](docs/architecture.md)
- [Methodology, Math & Design Rationale](docs/methodology_and_math.md)
- [Data Dictionary & Feature Schema](docs/data_dictionary.md)
- [Model Card & Limitations](docs/model_card.md)
- [Full Evaluation Report & Error Analysis](docs/evaluation.md)
- [User, API, Testing & Interview Guide](docs/user_and_api_guide.md)
