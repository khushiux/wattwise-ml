# WattWise ML — Model Card

## 1. Model Inventory (`models/`)

| Artifact Name | Model Family | Scope | Horizon / Purpose |
| :--- | :--- | :--- | :--- |
| `global_panel_lightgbm.joblib` | `LGBMRegressor` (Causal Normalized) | 18 observed clients | **Primary 1-step winner** + zero-shot unseen clients |
| `local_lightgbm_MT_309.joblib` | `LGBMRegressor` | `MT_309` | 1-step local tree benchmark & SHAP explainer base |
| `local_xgboost_MT_309.joblib` | `XGBRegressor` | `MT_309` | Cross-library gradient boosting comparison |
| `local_ridge_MT_309.joblib` | `RidgePipeline` (`StandardScaler + Ridge`) | `MT_309` | Linear ML baseline (trend extrapolation capable) |
| `local_ridge_lgbm_hybrid_MT_309.joblib` | `RidgeLGBMHybrid` | `MT_309` | Linear trend + LightGBM residual boosting |
| `direct_lightgbm_MT_309_h{4,24,48,96}.joblib` | `LGBMRegressor` | `MT_309` | Direct `1h, 6h, 12h, 24h` multi-horizon models |
| `cqr_lgbm_lower_MT_309.joblib` & `upper` | `LGBMRegressor` (`objective="quantile"`) | `MT_309` | 5th/95th quantiles for heteroscedastic 90% CQR intervals |
| `anomaly_residual_mad_MT_309.joblib` | `ContextResidualMADDetector` | `MT_309` | Hour × Weekend robust MAD residual detector |
| `anomaly_iforest_MT_309.joblib` | `ContextIsolationForestDetector` | `MT_309` | Multivariate context + volatility/streak detector |

---

## 2. Training & Evaluation Splits (`MT_309`, Chronological 70% / 15% / 15%)
- **Training (`70%`, `n = 97,708`):** `2011-01-08T00:15:00` to `2013-10-21T19:00:00`
- **Validation (`15%`, `n = 20,938`):** `2013-10-21T19:15:00` to `2014-05-27T21:30:00`
  *(Used exclusively for early stopping, model selection, CQR conformal calibration, Split Conformal radius, and fitting anomaly detectors.)*
- **Held-Out Test (`15%`, `n = 20,938`):** `2014-05-27T21:45:00` to `2015-01-01T00:00:00`
  *(Evaluated only once after design and thresholds are fixed.)*
- **Global Panel Holdout Clients:** `MT_026`, `MT_237`, `MT_334` (completely unseen during panel training).

---

## 3. Core Hyperparameters & Reproducibility
- **Random Seed:** `42` across all splits, tree learners, Isolation Forest, and synthetic anomaly injection.
- **Local LightGBM:** `n_estimators=800` (early stopping `40`), `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=30`, `subsample=0.8`, `colsample_bytree=0.8`.
- **Global Panel LightGBM:** `n_estimators=600` (early stopping `40`), `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.8`.
- **Local XGBoost:** `n_estimators=800` (early stopping `40`), `learning_rate=0.05`, `max_depth=6`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`.
- **Anomaly Detectors:** `ContextResidualMADDetector(z_threshold=3.5)`, `ContextIsolationForestDetector(contamination=0.01, n_estimators=200)`.

---

## 4. Intended Use, Out-of-Scope Applications & Limitations
- **Intended Use:** Research prototype, ML engineering portfolio demonstration, interactive load exploration, and educational study of time-series leakage prevention and conformal uncertainty.
- **Out-of-Scope:** Live grid operations, automated breaker/HVAC control, utility billing, confirmed equipment fault diagnosis, or electricity theft attribution.
- **Key Limitations:**
  1. **No Weather/Occupancy Inputs:** Outdoor temperature, humidity, and facility schedules are not present in UCI ID 321.
  2. **Leading-Zero Assumption:** Trimming pre-activation zeros assumes leading blocks represent unmonitored meters (no installation metadata exists).
  3. **Exchangeability & Autocorrelation:** Standard conformal guarantees degrade slightly under temporal correlation; tracked empirically with online ACI.
  4. **Synthetic Anomaly Benchmark Limits:** High recall on injected spikes/drops/shifts does not verify performance on real physical faults.
  5. **SHAP Non-Causality:** Attributions describe statistical model sensitivity, not physical cause-and-effect.
