import os
import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostRegressor
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from fusion_model import FusionNetwork

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

# Data
CATBOOST_TEST_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'catboost_test.csv')
TFT_DATA_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'driver_race_tft.csv')

# Models
CATBOOST_MODEL_PATH = os.path.join(PROJECT_ROOT, 'Models', 'catboost_model', 'catboost_v1.cbm')
TFT_MODEL_PATH = os.path.join(PROJECT_ROOT, 'Models', 'tft_model', 'best-model-v1.ckpt')
FUSION_MODEL_DIR = SCRIPT_DIR

def get_tft_predictions(df, tft_model_path, tft_data_path):
    print("Generating TFT predictions...")
    # Load full TFT data to get context
    tft_data = pd.read_csv(tft_data_path)
    
    # Ensure types
    tft_data['time_idx'] = tft_data['time_idx'].astype(int)
    tft_data['series_id'] = tft_data['series_id'].astype(str)
    tft_data['finish_position'] = tft_data['finish_position'].fillna(20.0)
    tft_data['dnf_flag'] = tft_data['dnf_flag'].astype(str)
    tft_data['rainfall_flag'] = tft_data['rainfall_flag'].astype(str)
    
    # We need to filter tft_data to match the rows in df (which is the test set)
    # But TFT needs history. So we need to create a dataset that INCLUDES the test rows
    # and their history.
    
    # Strategy:
    # 1. Identify the (series_id, time_idx) pairs in df
    # 2. Use the SAME dataset parameters as training
    # 3. Predict on the subset
    
    # Map df rows to series_id/time_idx
    # We assume df has 'Driver' and 'Season', 'Round'.
    # We need to reconstruct series_id or merge.
    
    # Let's merge df with tft_data to get the correct time_idx and series_id
    # df is catboost_test.csv
    
    # Common keys: Driver, Season, Round
    merge_keys = ['Driver', 'Season', 'Round']
    merged = pd.merge(df, tft_data, on=merge_keys, how='inner', suffixes=('', '_tft'))
    
    if merged.empty:
        raise ValueError("Merge failed. No common rows between CatBoost test set and TFT data.")
        
    # We need to predict for these specific time points.
    # We can filter the validation dataset.
    
    # Load Model
    best_tft = TemporalFusionTransformer.load_from_checkpoint(tft_model_path, weights_only=False)
    
    # Create Dataset from FULL data (to ensure history exists)
    # We use the parameters from the model
    
    # We need to set the "predict" mode to True and filter for our target time indices
    # This is tricky with TimeSeriesDataSet.
    # Easier way: Use the raw data, set the time index to be predicted.
    
    # Let's use the same logic as predict_tft.py but batch it.
    # Actually, we can just pass the merged dataframe to the dataset IF it has enough history.
    # But merged only has the test rows.
    
    # Better: Use the FULL tft_data, but filter the *prediction* to only the rows in 'merged'.
    
    # Create dataset
    max_encoder_length = 10
    max_prediction_length = 1
    training_cutoff = tft_data["time_idx"].max() - max_prediction_length

    training = TimeSeriesDataSet(
        tft_data[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="finish_position",
        group_ids=["series_id"],
        min_encoder_length=0, # Relaxed from 1
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["Driver", "Team"],
        time_varying_known_reals=["grid_position", "Round", "Season"],
        time_varying_unknown_reals=["finish_position", "avg_lap_time", "best_lap_time", "pit_count", "avg_tyre_life"],
        time_varying_unknown_categoricals=["dnf_flag", "rainfall_flag"],
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True
    )
    
    # Validation dataset with ALL data
    # CRITICAL FIX: We use predict=False to generate predictions for ALL time steps (backtesting),
    # not just the final future prediction.
    validation = TimeSeriesDataSet.from_dataset(training, tft_data, predict=False, stop_randomization=True)
    val_dataloader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)
    
    # Predict
    raw_predictions = best_tft.predict(val_dataloader, return_index=True)
    
    preds = raw_predictions.output.flatten().numpy()
    index = raw_predictions.index
    
    pred_df = index.copy()
    pred_df['tft_pred'] = preds
    
    # Now merge these predictions back to our target 'df'
    # pred_df has time_idx, series_id
    # merged has time_idx, series_id
    
    # Ensure types
    pred_df['time_idx'] = pred_df['time_idx'].astype(int)
    pred_df['series_id'] = pred_df['series_id'].astype(str)
    merged['time_idx'] = merged['time_idx'].astype(int)
    merged['series_id'] = merged['series_id'].astype(str)
    
    final_df = pd.merge(merged, pred_df, on=['time_idx', 'series_id'], how='inner')
    
    return final_df[['Driver', 'Season', 'Round', 'tft_pred']]

def get_catboost_predictions(df, model_path):
    print("Generating CatBoost predictions...")
    model = CatBoostRegressor()
    model.load_model(model_path)
    
    # We need to prepare the features exactly as in training
    # df is catboost_test.csv, so it should already have the lag features!
    # We just need to select the correct columns.
    
    target = 'finish_position'
    drop_cols = [target, 'dnf_flag']
    
    # We need to know the exact features used.
    # Ideally, we load them or infer them.
    # For now, let's exclude the known targets and non-features.
    # Note: 'tft_pred' might be in df if we merged earlier, we should exclude it if so.
    
    features = [c for c in df.columns if c not in drop_cols and c != 'tft_pred']
    
    # CatBoost handles extra columns gracefully usually, but let's be safe.
    # The model object has feature_names_
    try:
        model_features = model.feature_names_
        X = df[model_features]
    except:
        print("Warning: Could not get feature names from model. Using all columns except target.")
        X = df.drop(columns=drop_cols)
        
    preds = model.predict(X)
    return preds

def train_fusion():
    print("Loading Test Data (to be used as Fusion Training Data)...")
    if not os.path.exists(CATBOOST_TEST_FILE):
        raise FileNotFoundError(f"{CATBOOST_TEST_FILE} not found.")
        
    df = pd.read_csv(CATBOOST_TEST_FILE)
    
    # 1. Get TFT Predictions
    tft_preds_df = get_tft_predictions(df, TFT_MODEL_PATH, TFT_DATA_FILE)
    
    # Merge TFT preds into main df
    df = pd.merge(df, tft_preds_df, on=['Driver', 'Season', 'Round'], how='inner')
    
    # 2. Get CatBoost Predictions
    # Note: df now has 'tft_pred', we must exclude it from CatBoost input
    cat_preds = get_catboost_predictions(df, CATBOOST_MODEL_PATH)
    df['catboost_pred'] = cat_preds
    
    print(f"Combined Data Shape: {df.shape}")
    print(df[['Driver', 'Season', 'Round', 'finish_position', 'tft_pred', 'catboost_pred']].head())
    
    # 3. Prepare Fusion Dataset
    # Inputs: TFT Pred, CatBoost Pred, Grid Position
    # Target: Finish Position
    
    feature_cols = ['tft_pred', 'catboost_pred', 'grid_position']
    target_col = 'finish_position'
    
    # CRITICAL: Drop NaNs before training
    initial_len = len(df)
    df = df.dropna(subset=feature_cols + [target_col])
    if len(df) < initial_len:
        print(f"Warning: Dropped {initial_len - len(df)} rows containing NaNs from training set.")
    
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    
    # Scale Targets (0-1 range is much better for Neural Networks)
    y = y / 20.0
    
    # Split into Train/Val for Fusion
    # We'll use 80/20 of this set
    split = int(len(X) * 0.8)
    
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    # Normalize Inputs (CRITICAL for Neural Networks)
    from sklearn.preprocessing import StandardScaler
    import joblib
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    
    # Save scaler for inference
    scaler_path = os.path.join(FUSION_MODEL_DIR, 'fusion_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    # 4. Train Fusion Model (Weighted Average Search)
    print("Training Fusion Model (Finding Best Weights)...")
    
    best_mae = float('inf')
    best_weight = 0.5
    
    # Grid search for best CatBoost weight (0.0 to 1.0)
    # We assume Fusion = w * CatBoost + (1-w) * TFT
    # We ignore grid_position for this simple ensemble as it's already in the base models
    
    cat_preds = X_train[:, 1] # CatBoost is column 1
    tft_preds = X_train[:, 0] # TFT is column 0
    
    # Inverse scale targets for MAE calculation (to be interpretable)
    y_true = y_train * 20.0
    
    results = []
    
    for w in np.linspace(0, 1, 101): # Try 0.00, 0.01, ..., 1.00
        # Weighted Average
        # Note: Inputs are scaled, so we unscale them first for "physical" weighting
        # Actually, let's just use the raw values from df for this search to be safe/clear
        # But we already processed X_train. Let's stick to X_train but unscale.
        
        # Unscale features
        X_unscaled = scaler.inverse_transform(X_train)
        cat_p = X_unscaled[:, 1]
        tft_p = X_unscaled[:, 0]
        
        fusion_pred = (w * cat_p) + ((1 - w) * tft_p)
        
        mae = np.mean(np.abs(y_true - fusion_pred))
        results.append((w, mae))
        
        if mae < best_mae:
            best_mae = mae
            best_weight = w
            
    print(f"\nBest Weight Found: {best_weight:.2f} (CatBoost) / {1-best_weight:.2f} (TFT)")
    print(f"Best Training MAE: {best_mae:.4f}")
    
    # Save best weight
    import json
    weight_path = os.path.join(FUSION_MODEL_DIR, 'fusion_weights.json')
    with open(weight_path, 'w') as f:
        json.dump({'catboost_weight': best_weight}, f)
    print(f"Fusion weights saved to {weight_path}")

if __name__ == "__main__":
    train_fusion()
