# WattWise ML — User, API, Testing & Interview Guide

## 1. Reproducible Experiment Configuration

All paths, default client, forecast horizon, anomaly threshold, and random seed are configured centrally via [src/wattwise/config.py](../src/wattwise/config.py) and [.env.example](../.env.example) (no secrets required):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WATTWISE_DEFAULT_CLIENT` | `MT_309` | Primary representative client for local training & UI default |
| `WATTWISE_FORECAST_HORIZON_STEPS` | `96` | Default recursive rollout horizon (`96 × 15 min = 24 hours`) |
| `WATTWISE_ANOMALY_Z_THRESHOLD` | `3.5` (CLI) / `3.0` (env default) | Robust contextual MAD Z-score threshold |
| `WATTWISE_RANDOM_SEED` | `42` | Seed for tree models, Isolation Forest & synthetic injections |
| `WATTWISE_DATA_RAW_DIR` | `./data/raw` | Location for `LD2011_2014.txt` and `dataset_manifest.json` |
| `WATTWISE_DATA_PROCESSED_DIR` | `./data/processed` | Location for cached `panel_cohort.parquet` |
| `WATTWISE_MODELS_DIR` | `./models` | Serialized `.joblib` artifacts & SHA-256 metadata JSONs |

---

## 2. End-to-End CLI Pipeline Runbook

Activate `.venv` (`.\.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on macOS/Linux) and run:

```bash
# Step 1: Download & validate raw UCI dataset
python scripts/inspect_data.py --download --validate

# Step 2: Run 370-client EDA & generate 6 figures + reports/eda_report.md
python scripts/run_eda.py

# Step 3: Preprocess 21-client stratified cohort -> data/processed/panel_cohort.parquet
python scripts/prepare_data.py

# Step 4: Train 4-family forecasting suite + unseen-client evaluation
python scripts/train_forecaster.py

# Step 5: Calibrate Split Conformal, CQR & ACI intervals + 24-origin walk-forward backtest
python scripts/evaluate_models.py

# Step 6: Fit & benchmark Context Residual MAD and Isolation Forest detectors
python scripts/train_anomaly_detector.py

# Step 7: Compute global, local & Peak/Off-Peak SHAP artifacts
python scripts/run_explainability.py

# Optional: Regenerate visual architecture PNG diagrams in docs/assets/
python scripts/generate_architecture_diagram.py
```

---

## 3. Streamlit 6-Page Dashboard Guide (`streamlit run app.py`)

| Page | File | What You Can Do |
| :--- | :--- | :--- |
| **1. Overview** | [app.py](../app.py) | Inspect live workspace status (real files/artifacts), view dataset scope, preview any cohort client's daily profile, and navigate pages. |
| **2. Data Explorer** | [1_Data_Explorer.py](../pages/1_Data_Explorer.py) | Select any client, filter custom date ranges, switch resolution (`15min`, `1h`, `D`), inspect weekday vs. weekend profiles, Day × Hour heatmaps, and the full 370-client EDA table. |
| **3. Forecasting** | [2_Forecasting.py](../pages/2_Forecasting.py) | Compare `local_lightgbm` vs. `global_panel_lightgbm`, inspect **Tab 1** 1-step backtesting with 90% CQR/Split-Conformal bands, **Tab 2** genuine recursive multi-step future rollouts (`4–96` steps), and **Tab 3** interactive per-timestamp SHAP waterfall explanations. |
| **4. Anomaly Monitor** | [3_Anomaly_Monitor.py](../pages/3_Anomaly_Monitor.py) | Switch between `Context Residual MAD` and `Multivariate Isolation Forest`, tune thresholds (`|Z|` or contamination), filter dates, review neutral investigation reasons, and export alerts to CSV. |
| **5. Model Evaluation** | [4_Model_Evaluation.py](../pages/4_Model_Evaluation.py) | Inspect 4-family validation vs. test metrics, unseen-client results, hourly CQR vs. Split Conformal width curves, walk-forward horizon curves, synthetic anomaly benchmark, and global SHAP ranking. |
| **6. About & Limits** | [5_About.py](../pages/5_About.py) | Read dataset citation (`CC BY 4.0`), methodology summary, metric definitions, and responsible-use limitations. |

---

## 4. Optional FastAPI REST Service (`uvicorn wattwise.api:app --port 8000`)

| Endpoint | Method | Purpose & Validation |
| :--- | :--- | :--- |
| `/health` | `GET` | Returns service status, package version, cached client count (`21`), and trained artifact count (`13`). |
| `/clients` | `GET` | Lists sorted client IDs available in the cached Parquet cohort. |
| `/forecast` | `POST` | Runs `predict_recursive_horizon` beyond the latest observation (`horizon_steps` validated `1..96`; unknown client returns `404`). |
| `/anomaly/score` | `POST` | Scores held-out test observations via `residual_mad` or `isolation_forest` and returns flagged alerts with neutral explanations. |

Example forecast request:
```json
POST /forecast
{
  "client_id": "MT_309",
  "horizon_steps": 8,
  "model_choice": "auto"
}
```

---

## 5. Automated Testing Architecture (`pytest` — 41/41 Passing)

| Test Suite | Coverage |
| :--- | :--- |
| `tests/test_smoke.py` | Package version, portable config resolution, env overrides, logging file creation |
| `tests/test_data_validation.py` | Semicolon/decimal-comma parsing, leading-zero decimal detection, offline download failure, zip-slip protection, validation JSON |
| `tests/test_eda.py` | Per-client summary table, representative selection, lag ACF, 6 EDA figures & report |
| `tests/test_preprocessing.py` | Out-of-order sorting, duplicate averaging, gap insertion without zero-fill, causal-only ffill, 70/15/15 splits |
| `tests/test_features.py` | Cyclical midnight continuity, exact hand-verified lags/rolling stats, rejecting `lag < 1` |
| `tests/test_no_data_leakage.py` | Adversarial future perturbation invariance, strict `client_id` isolation, train-only scale fitting |
| `tests/test_forecasting.py` | Baselines, 4-family training, SHA-256 tamper rejection, recursive & direct rollouts |
| `tests/test_uncertainty.py` | Split Conformal, heteroscedastic CQR calibration, online ACI coverage tracking |
| `tests/test_anomaly.py` | Context MAD night spike detection, Isolation Forest flatline capture, 4-scenario synthetic benchmark |
| `tests/test_explainability.py` | TreeSHAP additivity, Ridge linear attribution fallback, neutral alert explanation text |
| `tests/test_dashboard_and_integration.py` | `AppTest` verification of all 6 Streamlit pages + end-to-end synthetic pipeline |
| `tests/test_api.py` | FastAPI `TestClient` checks for `/health`, `/clients`, `/forecast`, `/anomaly/score`, `404` & `422` handling |

---

## 6. 5-Minute Interview Walkthrough & Technical Q&A

### Structured Walkthrough
1. **Data Reality Check:** Explain how EDA on `140,256 × 370` cells revealed `212` late-starting clients (`20.15%` zeros), European decimal commas hidden after leading integer zeros, and a `0.82 kW – 37,608 kW` scale spread — motivating pre-activation trimming, `wMAPE`/`MASE` over `MAPE`, and strict `70/15/15` chronological splits.
2. **Leakage Guarantees & 4-Family Benchmark:** Walk through `shift(1).rolling(...)`, `tests/test_no_data_leakage.py`, and how `global_panel_lightgbm` (normalized causally by past-7d `roll_mean_672`) beat local `Ridge`, `LightGBM`, `XGBoost`, and `Ridge+LGBM` (`12.01 kW` test MAE) while generalizing zero-shot to `MT_026`, `MT_237`, and `MT_334` (`3.83%–8.88%` wMAPE).
3. **Multi-Step Honesty & Conformal Uncertainty:** Contrast 1-step backtests with genuine recursive rollouts and 24-origin walk-forward backtests; explain how **CQR** handles daytime heteroscedasticity (best Winkler score `72.04`) and **ACI** maintains `89.98%` empirical coverage under temporal drift.
4. **Context-Aware Anomaly Triage & SHAP:** Explain Hour × Day-Type MAD Z-scores + Isolation Forest (`zero_change_streak` for flatlines), why synthetic injection metrics are benchmarked separately without claiming real fault ground truth, and how TreeSHAP reveals `lag_96`, `lag_1`, and `roll_mean_4` as top drivers.

### Likely Interview Follow-Up Questions
- **Q: Why didn't you normalize Global Panel features by each client's overall mean?**
  *A:* Using the full-series mean leaks future validation/test magnitudes, and fails for unseen clients. Using `max(roll_mean_672, 0.1)` relies strictly on the prior 7 days (`<= t-1`) and works zero-shot on unseen meters.
- **Q: Why did Seasonal-Naive (`24h`) tie ML at `h=96` in your walk-forward backtest?**
  *A:* Without weather or occupancy covariates, `24h` ahead aligns directly with `lag_96` (same hour yesterday), so repeating yesterday's reading captures nearly all predictable daily structure; ML dominates at `15m–6h` where recent momentum (`lag_1`, `roll_mean_4`) still carries strong signal.
- **Q: Why not use standard deviation for residual anomaly detection?**
  *A:* Extreme spikes inflate standard deviation (masking anomalies), and a global threshold floods weekday business hours with false positives. Grouping by `(hour, is_weekend)` and using `1.4826 × MAD` keeps thresholds robust and context-aware.
