import os
import warnings
import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

INPUT_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'driver_race_tft.csv')
MODEL_DIR = SCRIPT_DIR
LOG_DIR = os.path.join(SCRIPT_DIR, 'logs')

def train_tft() -> None:
    """Trains a Temporal Fusion Transformer model on PyTorch Lightning."""
    print("Loading data...")
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found.")
    
    data = pd.read_csv(INPUT_FILE)

    data['time_idx'] = data['time_idx'].astype(int)
    data['series_id'] = data['series_id'].astype(str)
    data['finish_position'] = data['finish_position'].astype(float)
    data['target_observed'] = data['finish_position'].notna()
    data['dnf_flag'] = data['dnf_flag'].astype(str)
    data['rainfall_flag'] = data['rainfall_flag'].astype(str)
    data['finish_position'] = data['finish_position'].fillna(20.0)

    max_prediction_length = 1
    max_encoder_length = 10
    training_data = data[data['Season'] <= 2025].copy()
    validation_round = int(data.loc[data['Season'] == 2026, 'Round'].max())

    print("Creating TimeSeriesDataSet...")
    training = TimeSeriesDataSet(
        training_data,
        time_idx="time_idx",
        target="finish_position",
        group_ids=["series_id"],
        min_encoder_length=1,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["Driver", "Team"],
        categorical_encoders={
            "Driver": NaNLabelEncoder(add_nan=True),
            "Team": NaNLabelEncoder(add_nan=True),
            "__group_id__series_id": NaNLabelEncoder(add_nan=True),
            "dnf_flag": NaNLabelEncoder(add_nan=True),
            "rainfall_flag": NaNLabelEncoder(add_nan=True),
        },
        time_varying_known_reals=["grid_position", "Round", "Season"],
        time_varying_unknown_reals=[
            "finish_position", "avg_lap_time", "best_lap_time",
            "pit_count", "avg_tyre_life"
        ],
        time_varying_unknown_categoricals=["dnf_flag", "rainfall_flag"],
        target_normalizer=GroupNormalizer(groups=["series_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    known_series = set(training_data['series_id'])
    validation_data = data[data['series_id'].isin(known_series)].copy()
    validation = TimeSeriesDataSet.from_dataset(
        training,
        validation_data,
        predict=True,
        stop_randomization=True,
        allow_missing_timesteps=True,
    )

    batch_size = 32
    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size * 10, num_workers=0)

    print("Initializing TFT model...")
    tft = TemporalFusionTransformer.from_dataset(
        training, learning_rate=0.03, hidden_size=16, attention_head_size=1,
        dropout=0.1, hidden_continuous_size=8, output_size=7, loss=QuantileLoss(),
        log_interval=10, reduce_on_plateau_patience=4,
    )
    print(f"Number of parameters in network: {tft.size()/1e3:.1f}k")

    early_stop = EarlyStopping(monitor="val_loss", patience=10, mode="min")
    lr_logger = LearningRateMonitor()
    logger = TensorBoardLogger(LOG_DIR)

    checkpoint_callback = ModelCheckpoint(
        dirpath=MODEL_DIR,
        filename="best-model-2026-preus",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        enable_model_summary=True,
        gradient_clip_val=0.1,
        callbacks=[early_stop, lr_logger, checkpoint_callback],
        logger=logger,
    )

    print("Starting training...")
    trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

    best_model_path = checkpoint_callback.best_model_path
    print(f"Best model saved at: {best_model_path}")

    # ---- FIXED MODEL LOADING ----
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path, weights_only=False)

    prediction_result = best_tft.predict(val_dataloader, return_index=True)
    prediction_values = prediction_result.output.detach().cpu().numpy().reshape(-1)
    prediction_index = prediction_result.index.copy()
    prediction_index['prediction'] = prediction_values
    validation_actuals = data[
        ['series_id', 'time_idx', 'Driver', 'Season', 'Round', 'finish_position', 'target_observed']
    ]
    validation_results = prediction_index.merge(validation_actuals, on=['series_id', 'time_idx'], how='inner')
    validation_results = validation_results[
        (validation_results['Season'] == 2026)
        & (validation_results['Round'] == validation_round)
        & validation_results['target_observed']
        & validation_results['series_id'].isin(known_series)
    ]
    if validation_results.empty:
        raise ValueError('No classified 2026 results aligned with TFT validation predictions.')

    mae = mean_absolute_error(validation_results['finish_position'], validation_results['prediction'])
    print(f"2026 Round {validation_round} classified-result validation MAE: {mae:.4f} ({len(validation_results)} drivers)")
    output_dir = os.path.join(PROJECT_ROOT, 'Models', 'fusion_model')
    os.makedirs(output_dir, exist_ok=True)
    validation_results[
        ['Driver', 'Season', 'Round', 'finish_position', 'prediction']
    ].rename(columns={'finish_position': 'actual_position', 'prediction': 'tft_pred'}).to_csv(
        os.path.join(output_dir, 'tft_validation_2026.csv'),
        index=False,
    )

if __name__ == "__main__":
    train_tft()
