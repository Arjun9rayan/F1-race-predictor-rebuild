# F1 Race Predictor

This repository implements a Formula 1 race prediction pipeline using race-level driver features and two model families: CatBoost and a Temporal Fusion Transformer (TFT). The trained data now covers 2022-2026 while preserving the original pipeline architecture.

## Project status

The repo was originally built around 2022-2025 race data and uses a FastF1-based extraction flow with CatBoost and TFT prediction scripts. The maintenance and data expansion completed here preserve the existing structure while adding:

- audit-safe dataset validation and duplicate detection
- idempotent ingestion logic to avoid repeated race rows
- chronological train/validation splitting instead of random slicing
- regression tests that protect the data pipeline
- imported 2025 and 2026 race-level results, normalized to season round numbers
- separate 2026 CatBoost and TFT model artifacts trained against a 2026 holdout

## Repository structure

- Data_Collection/: dataset extraction and update pipeline
- Data_Preprocessing/: feature engineering and train/test generation
- Models/catboost_model/: CatBoost model training and inference
- Models/tft_model/: TFT training and prediction code
- Models/fusion_model/: fusion and ensemble logic
- tests/: regression checks for data integrity and leakage-safe splitting

## Data sources and update workflow

The imported source is `Data_Collection/f1_race_dataset_2025_2026.csv`. The 2026 United States GP has been removed from the repo copy so it can be forecast; the user's original download was not modified. The remaining data covers 24 events for 2025 and 16 events for 2026, ending at Singapore (Round 17). Supplied `Round` values were external event IDs, so the merged training data uses season round numbers matched by event name against the public Ergast-compatible schedule. The resulting race-level training file is `Data_Preprocessing/processed_f1_data_2022_2026.csv` with 2,155 rows across 2022-2026.

The FastF1 ingestion pipeline in `Data_Collection/dataset_get.py` can fetch schedule metadata from a public no-login source, but loading live lap-level session data may still require an F1 account or a valid FastF1 cache. Training on the imported CSV does not require account access.

To rebuild model inputs from the merged dataset:

```bash
cd "c:\Users\arjun\OneDrive\Desktop\f1 rebuild\F1-Race-Predictor"
C:/Users/arjun/AppData/Local/Programs/Python/Python312/python.exe -c "from Data_Preprocessing.preprocess_catboost import preprocess_catboost; from Data_Preprocessing.preprocess_tft import preprocess_for_tft; preprocess_catboost(); preprocess_for_tft()"
C:/Users/arjun/AppData/Local/Programs/Python/Python312/python.exe Models/catboost_model/train_catboost.py
C:/Users/arjun/AppData/Local/Programs/Python/Python312/python.exe Models/tft_model/train_tft.py
```

The refreshed models are saved as `Models/catboost_model/catboost_2026.cbm` and `Models/tft_model/best-model-2026-preus.ckpt`; earlier model artifacts are retained.

## Dataset validation and leakage rules

The actual project logic keeps the prediction cutoff aligned with the race being predicted. Rolling and lag features must only use earlier races, and the validation set is built chronologically rather than by random row order.

The critical safeguard added in the repo is the chronological split in Data_Preprocessing/preprocess_catboost.py. This prevents future-season leakage from being introduced when training or validating the CatBoost model.

## Model and prediction flow

The project follows the original architecture:

- CatBoost uses historical race features and lag/rolling features per driver
- TFT uses a sequence per driver with a time index
- fusion reads the configured 75/25 CatBoost/TFT weights from `Models/fusion_model/fusion_weights.json`; drivers without a TFT prediction use CatBoost alone

## Quick validation

Run the regression tests and smoke checks with:

```bash
cd "c:\Users\arjun\OneDrive\Desktop\f1 rebuild\F1-Race-Predictor"
C:/Users/arjun/AppData/Local/Programs/Python/Python312/python.exe -m pytest tests/test_pipeline.py -q
```

On the shared 2026 Singapore Round 17 classified-driver holdout (18 drivers), CatBoost scored MAE 2.1449 / RMSE 2.5385, TFT scored MAE 4.8637 / RMSE 5.5399, and the configured fusion scored MAE 2.3378 / RMSE 2.7990. Detailed results are in `Models/fusion_model/fusion_validation_2026_round_17.csv` and `Models/fusion_model/fusion_metrics_2026_round_17.json`.

The US GP forecast is saved to `Models/fusion_prediction_2026_round_18.csv` and was generated from data ending at Singapore Round 17. No starting-grid file was supplied, so predictors used default grid assumptions; provide the actual US GP grid before treating this as race-ready.

## Known limitations and assumptions

- Live lap-level collection through FastF1 may require F1 account access; the public fallback currently provides schedule metadata only.
- Missing or unavailable sessions are not fabricated; they are skipped and logged.
- The repo copy deliberately excludes the 2026 United States GP; the attached source in Downloads remains unchanged.
- The uploaded file has 127 rows without a numeric finish position. CatBoost excludes these rows; TFT fills missing historical targets with position 20, which can affect its fit.
- TFT scores only drivers whose series IDs were present during training; 2026-only driver entries use CatBoost-only predictions.
- The uploaded data was checked for schema, duplicate race/driver keys, and round mapping; its underlying results and feature values were not independently audited against official timing sources.

## Practical next steps for full extension

Next steps for further evaluation are:

1. verify the supplied race results and lap-derived features against trusted source data
2. obtain any missing 2026 events if available
3. assess whether missing finish positions should remain imputed for TFT or be excluded consistently
4. collect a valid starting grid before treating future-race smoke-test output as a forecast

## License

This project remains distributed under the repository's existing licensing conventions.
