# WattWise ML — Exploratory Data Analysis & Data Quality Report

## 1. Observations Directly Supported by the Data

- **Dataset Dimensions:** `140,256` timestamps × `370` clients (`15-minute` intervals).
- **Timestamp Coverage:** `2011-01-01T00:15:00` to `2015-01-01T00:00:00`.
- **Missing & Negative Values:** `0` explicit `NaN` cells; `0` negative values.
- **Zero Readings & Client Onboarding:**
  - `20.1511%` of all cells are `0.0`.
  - `158` clients have non-zero consumption at the very first timestamp, while `212` clients begin with a continuous block of leading zeros before their first non-zero reading.
  - `20` client(s) have an interquartile range (`IQR`) of `0.0 kW` (driven by >75% zero readings).
- **Cross-Client Scale Differences:** Client mean demand spans from `0.8181 kW` (minimum) to `106.6944 kW` (median) up to `37,607.9875 kW` (maximum) — spanning multiple orders of magnitude.

### Yearly Portfolio Trajectory (Observed)
| Year | Mean Portfolio Total (kW) | Mean Active Clients (>0 kW per interval) |
| :--- | ---: | ---: |
| 2011 | 122,716.73 | 158.43 |
| 2012 | 212,317.43 | 322.93 |
| 2013 | 222,736.77 | 337.15 |
| 2014 | 224,410.87 | 363.17 |
| 2015 | 124,214.20 | 367.00 |

### Top 5 Clients by Mean Consumption
| Client ID | Mean (kW) | Median (kW) | Max (kW) | Zero % | First Non-Zero Timestamp |
| :--- | ---: | ---: | ---: | ---: | :--- |
| MT_362 | 37607.99 | 24100.00 | 192800.00 | 25.04% | 2012-01-01T00:15:00 |
| MT_196 | 20744.15 | 20583.33 | 78541.67 | 0.02% | 2011-01-01T00:15:00 |
| MT_279 | 12038.97 | 12696.67 | 21414.17 | 0.07% | 2011-01-01T00:15:00 |
| MT_370 | 8722.36 | 0.00 | 30918.92 | 50.14% | 2013-01-01T00:15:00 |
| MT_208 | 6662.03 | 6899.16 | 14218.49 | 0.02% | 2011-01-01T00:15:00 |

### Representative Client Autocorrelation Structure
- **full_history_median_scale** (`MT_309`): lag-1 (15m) ACF = `0.9115`, lag-4 (1h) = `0.8139`, lag-96 (24h) = `0.8741`, lag-672 (7d) = `0.859`
- **high_scale** (`MT_196`): lag-1 (15m) ACF = `0.9786`, lag-4 (1h) = `0.9217`, lag-96 (24h) = `0.9407`, lag-672 (7d) = `0.9268`
- **late_starter** (`MT_178`): lag-1 (15m) ACF = `0.9974`, lag-4 (1h) = `0.989`, lag-96 (24h) = `0.9835`, lag-672 (7d) = `0.9604`
- **high_active_zero_rate** (`MT_347`): lag-1 (15m) ACF = `0.6217`, lag-4 (1h) = `0.6167`, lag-96 (24h) = `0.5451`, lag-672 (7d) = `0.4603`

## 2. Hypotheses Requiring Further Investigation (Not Confirmed Causes)

1. **Leading Zero Blocks Likely Represent Staggered Meter Onboarding (Not Zero Demand):**
   Many clients transition permanently from `0.0` to regular kW readings in 2012–2014. Because no metadata table accompanies `LD2011_2014.txt` specifying meter installation dates, we treat leading zero blocks as likely unmonitored/pre-connection periods rather than genuine zero demand, and we should restrict per-client modeling to each client's active window after its first non-zero observation (documented explicitly in preprocessing).
2. **Aggregate Portfolio Growth Reflects Client Additions as Much as Demand Growth:**
   Yearly mean portfolio demand rises alongside the average number of active clients, so aggregate forecasting without conditioning on active meter count would conflate onboarding with underlying load trends.
3. **Extreme High-Value Spikes or Sudden Mid-Series Zeros:**
   Sharp single-interval drops or surges may reflect meter resets, scheduled facility shutdowns, holiday schedules, or genuine load bursts. Without external facility logs or ground-truth maintenance records, **unusual observations are NOT labeled as confirmed faults or anomalies**.

## 3. Generated Figures
- `01_aggregate_historical_consumption.png`
- `02_zero_and_missingness_patterns.png`
- `03_representative_clients_timeseries.png`
- `04_hourly_and_weekly_patterns.png`
- `05_consumption_distributions.png`
- `06_autocorrelation_lags.png`
