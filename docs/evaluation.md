# WattWise ML — Evaluation Report & Error Analysis

All metrics below were computed directly on the **UCI ElectricityLoadDiagrams20112014** dataset (`140,256 × 370` raw; `21` stratified clients in `data/processed/panel_cohort.parquet`).

---

## 1. 4-Family 1-Step-Ahead Forecasting Comparison (`MT_309`, 15-min kW)

| Model | Family | Val MAE (kW) | Val RMSE (kW) | Test MAE (kW) | Test RMSE (kW) | Test wMAPE | Test MASE (vs 24h) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seasonal_naive_7d` | Baseline | 21.138 | 28.670 | 20.468 | 27.840 | 9.21% | 1.099 |
| `seasonal_naive_24h` | Baseline | 19.649 | 27.236 | 18.627 | 26.002 | 8.38% | 1.000 |
| `persistence` | Baseline | 15.792 | 21.877 | 14.918 | 21.421 | 6.71% | 0.801 |
| `local_ridge` | Linear ML | 13.406 | 18.248 | 12.872 | 17.651 | 5.79% | 0.691 |
| `local_xgboost` | Tree Ensemble | 12.930 | 17.169 | 12.446 | 16.968 | 5.60% | 0.668 |
| `local_lightgbm` | Tree Ensemble | 12.895 | 17.162 | 12.460 | 16.989 | 5.61% | 0.669 |
| `local_ridge_lgbm_hybrid` | Linear + Tree Hybrid | 12.842 | 17.220 | 12.343 | 16.831 | 5.56% | 0.663 |
| **`global_panel_lightgbm`** | **Panel ML (Winner)** | **12.554** | **16.963** | **12.005** | **16.445** | **5.40%** | **0.645** |

**Key Takeaways:**
- Every ML family decisively beats all naive baselines (`~35.5%` MAE reduction from `18.627 kW` Seasonal-Naive to `12.005 kW` Global Panel LightGBM).
- Pooling 18 clients via causal past-7-day scale normalization (`global_panel_lightgbm`) beat every single local model on both validation and held-out test, demonstrating cross-client transfer of daily/weekly load dynamics.
- Combining linear trend + non-linear residuals (`local_ridge_lgbm_hybrid`, `12.343 kW` test MAE) improved upon standalone `local_ridge` (`12.872`) and `local_lightgbm` (`12.460`).

---

## 2. Observed vs. Unseen Client Generalization (`global_panel_lightgbm`)

| Evaluation Scope | Client(s) | Test MAE (kW) | Test RMSE (kW) | Test wMAPE |
| :--- | :--- | ---: | ---: | ---: |
| **Observed Cohort Overall** | 18 training clients (future period) | 141.548 | 1,062.532 | **5.01%** |
| **Unseen Holdout Client** | `MT_026` | 1.900 | 2.623 | **8.88%** |
| **Unseen Holdout Client** | `MT_237` | 3.319 | 4.670 | **3.83%** |
| **Unseen Holdout Client** | `MT_334` | 3.447 | 5.872 | **4.59%** |

*Note:* High overall kW MAE/RMSE (`141.55 / 1,062.53 kW`) on the 18-client aggregate is driven by ultra-large industrial meters such as `MT_362` (`mean = 37,608 kW`); scale-normalized `wMAPE` stays low at `5.01%`.

---

## 3. Walk-Forward Multi-Step Backtest (`MT_309`, 24 Held-Out Test Origins)

| Horizon | Lead Time | Recursive LightGBM MAE (kW) | Direct LightGBM MAE (kW) | Seasonal-Naive 24h MAE (kW) |
| :--- | :--- | ---: | ---: | ---: |
| `h=1` | 15 min | **13.09** | **13.09** | 16.11 |
| `h=4` | 1 hour | **13.22** | 13.53 | 21.62 |
| `h=24` | 6 hours | **14.95** | 19.34 | 18.55 |
| `h=48` | 12 hours | 24.86 | 26.69 | **23.54** |
| `h=96` | 24 hours | 15.53 | 18.30 | **15.23** |

**Analysis:** Recursive LightGBM strongly outperforms Seasonal-Naive for short-to-medium horizons (`15m–6h`). At `24h` (`h=96`), error drops back down (better than `12h`!) because `h=96` aligns with the exact same time yesterday (`lag_96`), where Seasonal-Naive (`15.23 kW`) is nearly as accurate as ML without weather forecasts.

---

## 4. Prediction Interval Evaluation (`MT_309`, Target `90.0%` Coverage)

| Method | Split | Empirical Coverage | Avg Width (kW) | Median Width (kW) | Winkler Score |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `split_conformal` | Val (`r = 26.51 kW`) | 90.01% | 53.03 | 53.03 | 74.32 |
| `split_conformal` | Test | 90.33% | 53.03 | 53.03 | 74.69 |
| **`cqr_lgbm`** | Val (`q_hat = 4.06 kW`) | 90.01% | 57.40 | 56.64 | 72.47 |
| **`cqr_lgbm`** | **Test** | **93.62%** | 61.68 | 61.30 | **72.04 (Best)** |
| `aci_online` | Test (`gamma = 0.02`) | **89.98%** | **52.84** | **51.26** | 74.67 |

CQR achieved the lowest Winkler score (`72.04`) by widening intervals during volatile peak hours and tightening them overnight, while online ACI tracked the `90.0%` target almost exactly (`89.98%`).

---

## 5. Anomaly Detection Evaluation (`MT_309`, Controlled Synthetic vs. Real Monitoring)

*Disclaimer: Synthetic injections (`76` anomalous points over `20,938` test rows = `0.36%` prevalence, `seed=42`) verify detector behavior under controlled conditions and do not guarantee real-world fault detection.*

| Detector | Precision | Recall | F1 | FPR | Spike | Drop | Persistent Shift | Flatline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `residual_mad` | 0.222 | 0.632 | 0.329 | 0.0081 | 1.00 | 1.00 | 1.00 | 0.125 |
| `isolation_forest` | 0.153 | 0.618 | 0.245 | 0.0125 | 1.00 | 1.00 | 0.719 | **0.375** |
| `union_mad_or_iforest` | 0.139 | **0.737** | 0.234 | 0.0166 | 1.00 | 1.00 | 1.00 | **0.375** |

*Why is precision `~0.22`?* Because real background unusualness (`168` MAD flags = `0.802%` on unlabeled `MT_309` test rows) naturally triggers alongside `76` injected points at `0.36%` prevalence. Meanwhile, adding causal `zero_change_streak` and `rolling_std_2h` enabled Isolation Forest to catch frozen flatlines (`0.375` recall after streak accumulation) that residual magnitude detectors largely miss (`0.125`).

---

## 6. Global & Regime SHAP Findings (`local_lightgbm_MT_309`, `n = 1,000` Test Sample)

- **Top 5 Overall Features (Mean |SHAP| in kW):** `lag_96` (`12.48`), `lag_1` (`12.42`), `roll_mean_4` (`9.53`), `lag_672` (`6.83`), `hour_cos` (`4.20`).
- **Peak vs. Off-Peak Shift:** During night off-peak (`00–06h`), `lag_1` (`19.97`) and `lag_96` (`18.56`) dominate strongly; during daytime peak (`09–18h`), attribution spreads across calendar/recent-rolling features (`lag_96 = 9.91`, `lag_1 = 9.53`, `roll_mean_4 = 7.00`).
