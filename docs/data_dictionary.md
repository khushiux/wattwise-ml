# WattWise ML — Data Dictionary & Schema Reference

## 1. Raw Dataset (`data/raw/LD2011_2014.txt`)
- **Source:** UCI Machine Learning Repository (Dataset ID `321`), *ElectricityLoadDiagrams20112014*
- **Format:** Semicolon (`;`) delimited text with European decimal commas (`,`)
- **Dimensions:** `140,256` timestamps × `370` clients (`MT_001`–`MT_370`)
- **Time Range:** `2011-01-01T00:15:00` to `2015-01-01T00:00:00` at fixed `15-minute` (`900 s`) intervals
- **Units:** Kilowatts (`kW`)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)

---

## 2. Acquisition & Validation Artifacts

### `data/raw/dataset_manifest.json`
| Field | Type | Description |
| :--- | :--- | :--- |
| `dataset_name` | `string` | `"ElectricityLoadDiagrams20112014"` |
| `uci_dataset_id` | `int` | `321` |
| `source_url` | `string` | Official UCI static zip URL |
| `acquired_at_utc` | `string` | ISO-8601 UTC acquisition timestamp |
| `zip_size_bytes` / `extracted_size_bytes` | `int` | `261,335,609` bytes zip / `710,998,915` bytes extracted |
| `sha256_extracted` | `string` | SHA-256 hex digest of `LD2011_2014.txt` |

### `reports/metrics/data_validation_report.json`
Records `n_rows` (`140,256`), `n_clients` (`370`), `is_monotonic_increasing` (`true`), `duplicate_timestamps` (`0`), `missing_gap_intervals` (`0`), `total_missing_cells` (`0`), `negative_value_count` (`0`), `zero_value_count` (`10,457,342`, `20.1511%`), and `constant_clients` (`[]`).

---

## 3. Preprocessed Cohort Panel (`data/processed/panel_cohort.parquet`)

Contains `21` stratified clients across all consumption scales (`MT_003`, `MT_026`, `MT_033`, `MT_071`, `MT_104`, `MT_123`, `MT_161`, `MT_168`, `MT_198`, `MT_200`, `MT_237`, `MT_239`, `MT_244`, `MT_264`, `MT_274`, `MT_284`, `MT_290`, `MT_309`, `MT_319`, `MT_334`, `MT_362`), totaling `2,646,374` rows.

| Column | Dtype | Description |
| :--- | :--- | :--- |
| `timestamp` | `datetime64[ns]` | Regular 15-minute timestamp, monotonic per client |
| `client_id` | `string` | Meter identifier |
| `consumption_kw` | `float64` | Active-window electricity consumption in kW (leading pre-onboarding zeros trimmed; mid-series zeros preserved) |
| `is_missing_raw` | `int8` | `1` if missing prior to optional causal forward-fill, else `0` |

---

## 4. Engineered Forecasting Features (`src/wattwise/data/features.py`)

| Feature | Dtype | Definition & Leakage Guarantee |
| :--- | :--- | :--- |
| `hour`, `minute`, `dayofweek`, `day`, `month` | `int16` | Deterministic calendar attributes of prediction target timestamp `t` |
| `is_weekend` | `int8` | `1` if Saturday/Sunday (`dayofweek >= 5`), else `0` |
| `hour_sin`, `hour_cos` | `float64` | Cyclical time-of-day encodings (`2*pi*(hour + minute/60)/24`) |
| `dow_sin`, `dow_cos` | `float64` | Cyclical day-of-week encodings (`2*pi*dayofweek/7`) |
| `doy_sin`, `doy_cos` | `float64` | Cyclical day-of-year encodings (`2*pi*dayofyear/365.25`) |
| `is_dst_transition_day` | `int8` | `1` on EU/Portugal March/October DST transition Sundays |
| `lag_1`, `lag_2`, `lag_4`, `lag_8` | `float64` | Short-term lags: `15m, 30m, 1h, 2h` ago (grouped by `client_id`) |
| `lag_96`, `lag_192`, `lag_672` | `float64` | Seasonal lags: `24h, 48h, 7d` ago (grouped by `client_id`) |
| `roll_mean_4`, `roll_std_4` | `float64` | Mean and std of `[t-4..t-1]` via `shift(1).rolling(4)` |
| `roll_mean_96`, `roll_std_96`, `roll_min_96`, `roll_max_96` | `float64` | Mean, std, min, max of `[t-96..t-1]` via `shift(1).rolling(96)` |
| `roll_mean_672`, `roll_std_672` | `float64` | Mean and std of `[t-672..t-1]` via `shift(1).rolling(672)` |
| `ewm_mean_16` | `float64` | Causal shifted EWMA (`shift(1).ewm(span=16).mean()`) |
| `diff_lag1_lag2`, `diff_lag1_lag96`, `diff_lag1_lag672` | `float64` | Recent 15m ramp, 24h delta, and 7d delta from past lags only |
| `log_scale_anchor` | `float64` | *(Panel model only)* `log1p(max(roll_mean_672, 0.1))` |

---

## 5. Model Artifact Metadata Schema (`models/*_metadata.json`)

Every `.joblib` artifact is paired with a JSON manifest storing `model_name`, `model_type`, `trained_at_utc`, `dataset_sha256`, `client_scope`, `train_period`, `val_period`, `feature_names` (exact training column order), `target_definition`, `target_units` (`"kW"`), `horizon_steps`, `hyperparameters`, `random_seed`, `validation_metrics`, `library_versions`, `preprocessing_assumptions`, and `artifact_sha256`.
