# WattWise ML — System Architecture

## 1. Visual System Architecture

![WattWise ML End-to-End System Architecture](assets/architecture_diagram.png)

## 2. Chronological Split, Zero-Leakage & Calibration Protocol

![WattWise ML Chronological Split and Zero-Leakage Protocol](assets/ml_pipeline_flow.png)

---

## 3. Architectural Layers & Module Responsibilities

WattWise ML strictly separates **data ingestion**, **leakage-safe transformation**, **ML modeling/calibration**, **explainability**, and **presentation** so business logic can be unit-tested independently of Streamlit or FastAPI.

### Layer 1 — Data Acquisition, Validation & EDA (`src/wattwise/data/`)
- [download.py](../src/wattwise/data/download.py): Streams the official UCI dataset archive (`ID 321`), validates zip integrity (`testzip()`), prevents zip-slip path traversal via `_safe_extract_member()`, computes SHA-256 checksums, and records provenance in `data/raw/dataset_manifest.json`. Raises `DatasetDownloadError` with manual download instructions on failure rather than ever substituting synthetic data.
- [loader.py](../src/wattwise/data/loader.py): Samples top and mid-file byte offsets (`inspect_raw_header`) to auto-detect semicolon `;` delimiters and European decimal commas `,` (necessary because early 2011 rows contain only integer `0`s while later rows use `,` decimals), then parses readings while preserving genuine zeros and `NaN`s.
- [validation.py](../src/wattwise/data/validation.py): Audits monotonicity, duplicate timestamps, 15-minute (`900 s`) interval consistency, missingness, negative readings, and constant/all-zero clients, emitting `reports/metrics/data_validation_report.json`.
- [eda.py](../src/wattwise/data/eda.py): Computes per-client summary metrics (`reports/metrics/client_eda_summary.csv`), leading-zero onboarding counts (`212/370`), lag autocorrelations (`1, 4, 96, 672`), and 6 diagnostic PNG figures.

### Layer 2 — Preprocessing & Feature Store (`src/wattwise/data/`)
- [preprocessing.py](../src/wattwise/data/preprocessing.py): Enforces chronological sorting, resolves duplicate timestamps (`mean` or `first`), reindexes onto a regular `15min` grid, trims continuous pre-onboarding leading zeros per client while retaining genuine mid-series zeros, supports causal-only forward fill (`0` by default; never backfills), performs strict `70% / 15% / 15%` chronological splits, and caches the 21-client stratified cohort (`2,646,374` rows) to `data/processed/panel_cohort.parquet`.
- [features.py](../src/wattwise/data/features.py): Generates deterministic calendar + cyclical `sin/cos` encodings, EU DST transition flags, strictly lagged consumption (`lag_1..lag_672`), `shift(1).rolling(...)` window stats, shifted EWMA (`span=16`), and recent deltas grouped strictly by `client_id`.

### Layer 3 — Modeling, Uncertainty, Anomaly Detection & Explainability
- **Forecasting (`src/wattwise/forecasting/`):**
  - [baselines.py](../src/wattwise/forecasting/baselines.py): Persistence (`lag_1`) and Seasonal-Naive (`lag_96` 24h, `lag_672` 7d).
  - [train.py](../src/wattwise/forecasting/train.py): Trains standardized `Ridge`, `LGBMRegressor`, `XGBRegressor`, `RidgeLGBMHybrid`, Direct Multi-Horizon `LGBMRegressor` (`h in {4, 24, 48, 96}`), and Global Panel `LGBMRegressor` using causal `roll_mean_672` scale normalization.
  - [predict.py](../src/wattwise/forecasting/predict.py): Verifies SHA-256 checksum + feature schema before loading artifacts, and executes 1-step, panel, direct-horizon, and recursive multi-step rollouts (`booster_.predict` fast path).
  - [uncertainty.py](../src/wattwise/forecasting/uncertainty.py): Implements validation-calibrated Split Conformal, Conformalized Quantile Regression (`CQR`), and online Adaptive Conformal Inference (`ACI`).
  - [evaluation.py](../src/wattwise/forecasting/evaluation.py): Runs 24-origin walk-forward backtests, hourly error/width analysis, and generates comparison plots.
- **Anomaly Detection (`src/wattwise/anomaly/`):**
  - [residual_detector.py](../src/wattwise/anomaly/residual_detector.py): `ContextResidualMADDetector` calibrating `(hour, is_weekend)` median and scaled MAD on validation residuals.
  - [isolation_forest.py](../src/wattwise/anomaly/isolation_forest.py): `ContextIsolationForestDetector` over observed kW, residuals, 1h/2h rolling std, causal `zero_change_streak`, step delta, and cyclical time.
  - [evaluation.py](../src/wattwise/anomaly/evaluation.py): Seeded 4-scenario synthetic injection benchmark (`spike`, `drop`, `persistent_shift`, `flatline`) plus unlabeled real-test monitoring.
- **Explainability (`src/wattwise/explainability/`):**
  - [shap_explainer.py](../src/wattwise/explainability/shap_explainer.py): Exact `TreeExplainer` global importance, local waterfall attributions, linear Ridge fallback, and Peak vs. Off-Peak regime shifts.
  - [anomaly_explanation.py](../src/wattwise/explainability/anomaly_explanation.py): Generates neutral, contextual alert explanations without claiming unverified physical faults or theft.

### Layer 4 — Artifact Integrity & Serving Flow

```mermaid
sequenceDiagram
    participant Client as User / Browser / API Client
    participant UI as Streamlit UI or FastAPI
    participant Cache as Parquet Cache & Config
    participant Guard as Artifact Loader (SHA-256 + Schema)
    participant Engine as Forecaster / CQR / MAD / SHAP

    Client->>UI: Select client_id & horizon / detector
    UI->>Cache: Load cached client slice (panel_cohort.parquet)
    UI->>Guard: load_model_artifact(path)
    Guard->>Guard: Verify *_metadata.json + SHA-256 hash + feature_names
    Guard-->>UI: Verified model object & metadata
    UI->>Engine: Compute 1-step backtest / recursive rollout / alerts / SHAP
    Engine-->>Client: Render Plotly charts, tables, or typed JSON response
```

---

## 4. Configuration, Logging & Deployment Topology
- [config.py](../src/wattwise/config.py): Resolves all directory paths relative to `project_root` or `.env` overrides (`WATTWISE_DATA_RAW_DIR`, `WATTWISE_MODELS_DIR`, etc.).
- [logging_config.py](../src/wattwise/utils/logging_config.py): Configures non-duplicating console + UTF-8 file logging (`logs/wattwise.log`).
- **Serving Ports:** Streamlit dashboard runs on port `8501`; optional FastAPI service runs on port `8000`. Docker mounts `./data`, `./models`, `./reports`, and `./logs` at runtime so large raw data and model binaries stay out of the container image.
