# Modeling Notes & Hyperparameters

*   **CatBoost Model**: Optimized via MAE with iterations=1000, learning_rate=0.05, depth=6.
*   **TFT Model**: sequence encoder length=10, forecasting horizon=1, learning_rate=0.03.

## Telemetry Challenges

FastF1 weather variables don't strictly align with lap numbers; we perform retroactive backwards merge-asof. DNF detections require strict mapping of session signals.

*Final project polish and validations completed successfully.*
