# Implementation audit and execution plan

## Audit summary

The repository is organized around a FastF1 ingestion pipeline, a race-level feature aggregation step, and two prediction models:

- CatBoost regression for race finishing position
- TFT sequence prediction for driver-level race outcomes
- a simple fusion step that combines CatBoost and TFT scores using a 75/25 weighting

The project is already structured in a way that preserves the core workflow, but the main gaps were:

1. no explicit validation of the processed dataset schema
2. no duplicate-safe update process for repeated downloads
3. no chronology-safe train/validation split
4. no automated regression tests for the data pipeline

## Files inspected

- Data_Collection/dataset_get.py
- Data_Preprocessing/aggregate_laps_to_race.py
- Data_Preprocessing/preprocess_catboost.py
- Data_Preprocessing/preprocess_tft.py
- Models/catboost_model/train_catboost.py
- Models/catboost_model/predict_catboost.py
- Models/tft_model/train_tft.py
- Models/tft_model/predict_tft.py
- predict_next_race.py
- evaluate_season_2025.py
- README.md

## Required extension path

### 1. Data update

Use the existing FastF1 extraction route, but add:

- validation of missing columns and duplicate race/driver rows
- merge logic that appends only new data
- idempotent CSV saves
- explicit update metadata file

### 2. Feature engineering

Keep the current lag/rolling features but enforce chronological validation. The model must be trained on earlier seasons and validated on later seasons, with the feature engineering step still using only information available at the prediction cutoff.

### 3. Model training

Preserve the existing CatBoost and TFT architecture, but retrain using the updated dataset and a leakage-safe split. The validation cutoff should be time-based and not random.

### 4. Ensemble and inference

Retain the current CatBoost + TFT blend, but confirm that the ensemble weights are evaluated on validation data only and that both models are producing compatible position scores.

### 5. Testing and documentation

Add regression tests for the critical pipeline checks and document the supported commands for dataset refresh, training, evaluation, and prediction.

## Completed results

- Imported `Data_Collection/f1_race_dataset_2025_2026.csv` and mapped external event IDs to season round numbers using public schedule metadata.
- Removed only the 22 2026 United States GP driver rows from the repo's imported source copy and merged training dataset. The original downloaded attachment was left unchanged.
- Built `Data_Preprocessing/processed_f1_data_2022_2026.csv` with 2,155 rows. 2025 retains 24 events; 2026 retains 16 events through Singapore Round 17. No duplicate season/round/race/driver keys remain.
- Rebuilt CatBoost and TFT preprocessing inputs. CatBoost trains on 2022-2025 and validates on the retained 2026 data (1,748 train rows, 283 validation rows); TFT uses 2,155 driver/race rows.
- Retrained and saved the pre-US model artifacts: `Models/catboost_model/catboost_2026.cbm` and `Models/tft_model/best-model-2026-preus.ckpt`.
- Wired prediction defaults to the refreshed models and merged data; fusion reads and validates the configured 75/25 weights.
- Shared 2026 Singapore Round 17 holdout (18 classified drivers): CatBoost MAE/RMSE 2.1449/2.5385; TFT 4.8637/5.5399; fusion 2.3378/2.7990.
- Generated `Models/fusion_prediction_2026_round_18.csv` for the US GP using history ending at Singapore Round 17. No starting grid was supplied, so default grid assumptions were used.
- Regression suite: 4 tests passed.

## Limitations

- The repo copy intentionally omits the 2026 US GP to enable prediction; the original downloaded attachment was not edited.
- 127 rows have missing finish positions. CatBoost drops them; TFT currently imputes them as position 20.
- Data was structurally validated and round-mapped but not independently verified against official timing data.
- The public no-login fallback supplies schedule metadata; FastF1 session downloads may still require account access or cached data.
- The single-race ensemble holdout is small and the requested fixed 75/25 blend underperformed CatBoost alone; additional race holdouts are needed before judging generalization.
- A real starting grid is needed for meaningful future-race predictions. TFT-only-unseen drivers receive CatBoost-only predictions.
