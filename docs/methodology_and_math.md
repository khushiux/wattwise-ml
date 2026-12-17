# WattWise ML — Methodology, Mathematics & Design Rationale

This document explains *why* every modeling, statistical, and engineering choice in WattWise ML was made and documents the exact mathematical formulations behind each component.

---

## 1. Real-Data Discoveries Driving the Design

Exploratory analysis on the full `140,256 × 370` UCI `ElectricityLoadDiagrams20112014` matrix revealed four structural properties that shaped the pipeline:
1. **Staggered Onboarding (`212 / 370` Leading-Zero Clients):** `158` clients have positive demand at `2011-01-01 00:15:00`, while `212` start with continuous blocks of `0.0` before activating in 2012–2014 (`20.15%` overall zero rate). *Design response:* `preprocess_single_client(trim_leading_zeros=True)` trims strictly before a client's first positive reading while preserving all genuine mid-series zeros.
2. **4-Order-of-Magnitude Scale Spread:** Client mean demand spans `0.8181 kW` to `37,607.99 kW` (`median = 106.69 kW`). *Design response:* Unscaled MAE/RMSE cannot compare across clients, and standard percentage error (MAPE) explodes on zeros. We report **wMAPE**, **nRMSE**, and **MASE** alongside kW errors, and normalize panel targets by each client's causal past-7-day scale.
3. **Strong Multi-Scale Autocorrelation:** On `MT_309`, Pearson autocorrelation is `0.9115` at lag `1` (`15 min`), `0.8741` at lag `96` (`24 hours`), and `0.8590` at lag `672` (`7 days`), confirming strong intra-day and weekly periodicity.
4. **European Decimal Commas After Leading Zeros:** Early 2011 rows contain only integer `0`s while active rows use European decimal commas (e.g., `16,49746`). *Design response:* `inspect_raw_header` samples mid-file offsets when early rows contain no decimal separator.

---

## 2. Leakage-Safe Feature Engineering & Causal Scale Normalization

At prediction origin for target timestamp $t$, **only** observations $y_{\tau}$ with $\tau \le t - 1$ and deterministic calendar attributes of $t$ are allowed:

### A. Cyclical Calendar Encodings
To preserve continuity across midnight (`23:45` $\rightarrow$ `00:00`) and week boundaries (`Sun` $\rightarrow$ `Mon`), time-of-day $h_t = \text{hour} + \frac{\text{minute}}{60}$, day-of-week $d_t \in \{0,\dots,6\}$, and day-of-year $y_t$ are encoded on the unit circle:
$$\text{hour\_sin}_t = \sin\left(\frac{2\pi h_t}{24}\right), \quad \text{hour\_cos}_t = \cos\left(\frac{2\pi h_t}{24}\right)$$
We also compute `is_weekend` and `is_dst_transition_day` (last Sundays of March and October for European/Portuguese grid context).

### B. Strictly Shifted Lags, Rolling Windows & EWMA
All autoregressive features are grouped by `client_id` so one meter's tail never enters another meter's head:
- **Lags:** $y_{t-1}, y_{t-2}, y_{t-4}, y_{t-8}, y_{t-96}, y_{t-192}, y_{t-672}$ (`lag_k = grouped.shift(k)` with $k \ge 1$).
- **Shifted Rolling Windows:** Computed on $s_t = y_{t-1}$ (`shift(1)`) over windows $w \in \{4, 96, 672\}$ (`1h`, `24h`, `7d`), ensuring $y_t$ is never inside its own window.
- **Causal Panel Scale Anchor:** For the Global Panel LightGBM, we define:
  $$S_t = \max\left(\text{roll\_mean\_672}_t,\; 0.1\right)$$
  and normalize all lag/rolling features and target $y_t^{\text{ratio}} = y_t / S_t$ (plus `log_scale_anchor = log1p(S_t)`). Because $S_t$ depends exclusively on $[t-672, \dots, t-1]$, it contains **zero future leakage** and enables **zero-shot inference on completely unseen clients** without needing training-set lookup tables.

---

## 3. 4-Family Forecasting Suite & Multi-Step Strategies

| Family | Model(s) | Strengths & Role |
| :--- | :--- | :--- |
| **1. Naive Baselines** | `Persistence` ($\hat{y}_t = y_{t-1}$), `Seasonal-Naive 24h` ($y_{t-96}$), `Seasonal-Naive 7d` ($y_{t-672}$) | Non-parametric sanity checks; `Seasonal-Naive` requires no recursive feedback up to 24h/7d. |
| **2. Linear ML** | Standardized `Ridge` ($\alpha = 10.0$) | Smooth linear combination of lags + cyclical features; capable of linear trend extrapolation unlike decision trees. |
| **3. Local Tree Ensembles** | `LGBMRegressor`, `XGBRegressor`, `RidgeLGBMHybrid` | Captures non-linear hour $\times$ weekday interactions. `RidgeLGBMHybrid` fits Ridge first, then trains LightGBM on training residuals $y_t - \hat{y}_t^{\text{ridge}}$. |
| **4. Global Panel ML** | `global_panel_lightgbm` | Pools `18` diverse clients via causal $S_t$ normalization to learn shared load dynamics and generalize to unseen clients. |

### Recursive vs. Direct Multi-Horizon Forecasting
- **1-Step Historical Backtesting:** Evaluates $\hat{y}_t$ given true $y_{\le t-1}$.
- **Recursive Multi-Step Rollout (`predict_recursive_horizon`):** Starting from origin $t_0$, predicts $\hat{y}_{t_0+1}$, appends it to the lag/rolling buffer, recomputes all features for $t_0+2$, and iterates up to `96` steps (`24 hours`). Errors can compound over longer lead times.
- **Direct Multi-Horizon (`build_direct_horizon_dataset`):** Trains separate LightGBM models for lead times $h \in \{4, 24, 48, 96\}$ (`1h, 6h, 12h, 24h`), pairing origin lags ($\le t-1$) with deterministic future calendar features at target timestamp $t + h - 1$.

---

## 4. Evaluation Metrics (Why No Raw MAPE)

With `20.15%` zeros in the raw grid, $\text{MAPE} = \frac{1}{n}\sum \frac{|y_t - \hat{y}_t|}{|y_t|}$ is undefined or explodes near zero. We use:
- $\text{MAE} = \frac{1}{n}\sum_{t=1}^n |y_t - \hat{y}_t|$ (kW)
- $\text{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^n (y_t - \hat{y}_t)^2}$ (kW)
- $\text{wMAPE} = 100 \times \frac{\sum |y_t - \hat{y}_t|}{\sum |y_t|}$ (%) — well-defined whenever total demand $> 0$.
- $\text{MASE}_{24\text{h}} = \frac{\text{MAE}_{\text{model}}}{\text{MAE}_{\text{seasonal\_naive\_24h}}}$ — values $< 1.0$ outperform 24h seasonal naive.

---

## 5. Conformal Uncertainty Quantification (Split, CQR & ACI)

For miscoverage level $\alpha = 0.10$ (target `90%` prediction interval):

1. **Split Conformal (Constant Width):**
   Computes validation absolute residuals $r_i = |y_i - \hat{y}_i|$ and finite-sample quantile $\hat{q} = \text{Quantile}\!\left(r, \frac{\lceil (n_{\text{val}}+1)(1-\alpha)\rceil}{n_{\text{val}}}\right)$, yielding $[\max(0, \hat{y}_t - \hat{q}),\; \hat{y}_t + \hat{q}]$.
2. **Conformalized Quantile Regression (CQR — Romano et al.):**
   Fits lower ($\alpha/2 = 0.05$) and upper ($1 - \alpha/2 = 0.95$) LightGBM quantile models on the first `90%` of `train` (with the last `10%` of `train` for early stopping, leaving `val` strictly untouched!). On `val`, computes conformity scores:
   $$E_i = \max\left(\hat{q}_{\text{low}}(x_i) - y_i,\; y_i - \hat{q}_{\text{high}}(x_i)\right)$$
   and calibrates $\hat{q}_{\text{cqr}}$ as the finite-sample $(1-\alpha)$ quantile of $E$. Test intervals $[\max(0, \hat{q}_{\text{low}} - \hat{q}_{\text{cqr}}),\; \hat{q}_{\text{high}} + \hat{q}_{\text{cqr}}]$ adapt naturally to heteroscedasticity (wider during volatile daytime peaks, narrower overnight).
3. **Adaptive Conformal Inference (ACI — Gibbs & Candès):**
   Handles temporal drift by updating $\alpha_t$ online across the test stream:
   $$\alpha_{t+1} = \text{clip}\!\left(\alpha_t + \gamma(\alpha - \mathbb{1}[y_t \notin \hat{C}_t]),\; 0.005,\; 0.50\right)$$
   using a trailing sliding window (`672` steps = 7 days) of absolute residuals.
4. **Winkler Proper Scoring Rule:**
   $$W_t = (u_t - l_t) + \frac{2}{\alpha}(l_t - y_t)\mathbb{1}[y_t < l_t] + \frac{2}{\alpha}(y_t - u_t)\mathbb{1}[y_t > u_t]$$
   Rewards narrow intervals while heavily penalizing miscoverage.

---

## 6. Context-Aware Anomaly Detection & SHAP Explainability

1. **Context Residual MAD Z-Score (`ContextResidualMADDetector`):**
   Groups validation residuals $r_t = y_t - \hat{y}_t$ into `48` `(hour, is_weekend)` buckets to estimate bucket median $\tilde{r}_c$ and robust scale $\hat{\sigma}_c = 1.4826 \times \text{median}(|r - \tilde{r}_c|)$. Flagged when $|(r_t - \tilde{r}_{c(t)}) / \hat{\sigma}_{c(t)}| \ge 3.5$. Robust against outlier inflation and avoids flagging normal weekday business peaks.
2. **Multivariate Context Isolation Forest (`ContextIsolationForestDetector`):**
   Operates on `[observed_kw, residual_kw, abs_residual_kw, rolling_std_1h, rolling_std_2h, zero_change_streak, step_delta_15m, hour_sin, hour_cos, is_weekend]`. Adding `rolling_std_2h` and causal `zero_change_streak` allows detection of **frozen/flatlined meters** whose raw value looks ordinary.
3. **TreeSHAP Attribution:**
   Explains tree forecasts via exact additive decomposition $\hat{y}(x) = \phi_0 + \sum_{j=1}^p \phi_j(x)$, verified in `tests/test_explainability.py`. Attributions describe statistical model sensitivity and **never** establish physical causation.
