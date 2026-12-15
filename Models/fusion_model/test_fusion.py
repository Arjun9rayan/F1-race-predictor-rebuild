import os
import pandas as pd
import numpy as np
import torch
from catboost import CatBoostRegressor
from pytorch_forecasting import TemporalFusionTransformer
from fusion_model import FusionNetwork
from train_fusion import get_tft_predictions, get_catboost_predictions, CATBOOST_TEST_FILE, TFT_MODEL_PATH, TFT_DATA_FILE, CATBOOST_MODEL_PATH, FUSION_MODEL_DIR

def test_fusion():
    print("Loading Test Data...")
    if not os.path.exists(CATBOOST_TEST_FILE):
        raise FileNotFoundError(f"{CATBOOST_TEST_FILE} not found.")
        
    df = pd.read_csv(CATBOOST_TEST_FILE)
    
    # 1. Get Base Model Predictions
    print("Getting Base Model Predictions (this might take a moment)...")
    # We use the helpers from train_fusion to ensure consistency
    tft_preds_df = get_tft_predictions(df, TFT_MODEL_PATH, TFT_DATA_FILE)
    df = pd.merge(df, tft_preds_df, on=['Driver', 'Season', 'Round'], how='inner')
    
    cat_preds = get_catboost_predictions(df, CATBOOST_MODEL_PATH)
    df['catboost_pred'] = cat_preds
    
    # 2. Prepare Data
    feature_cols = ['tft_pred', 'catboost_pred', 'grid_position']
    target_col = 'finish_position'
    
    # Check for NaNs
    initial_len = len(df)
    df = df.dropna(subset=feature_cols + [target_col])
    if len(df) < initial_len:
        print(f"Warning: Dropped {initial_len - len(df)} rows containing NaNs.")
    
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    
    # Use the same split as training to evaluate on the HELD OUT set (last 20%)
    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]
    df_test = df.iloc[split:].copy()
    
    # Load Scaler and Transform
    import joblib
    scaler_path = os.path.join(FUSION_MODEL_DIR, 'fusion_scaler.pkl')
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run train_fusion.py first.")
        
    scaler = joblib.load(scaler_path)
    X_test = scaler.transform(X_test)
    
    print(f"Testing on {len(X_test)} samples (20% holdout from Fusion training)...")
    
    # 3. Load Fusion Weights
    import json
    weight_path = os.path.join(FUSION_MODEL_DIR, 'fusion_weights.json')
    print(f"Loading Fusion Weights from {weight_path}...")
    if not os.path.exists(weight_path):
         raise FileNotFoundError(f"Fusion weights not found at {weight_path}. Run train_fusion.py first.")

    with open(weight_path, 'r') as f:
        data = json.load(f)
        w = data['catboost_weight']
        
    print(f"Using Weights: {w:.2f} CatBoost + {1-w:.2f} TFT")
    
    # 4. Predict
    # X_test is scaled. We need to unscale it to apply the weights directly on predictions.
    # Or we can just use the raw df_test columns which is easier and safer.
    
    cat_p = df_test['catboost_pred'].values
    tft_p = df_test['tft_pred'].values
    
    fusion_preds = (w * cat_p) + ((1 - w) * tft_p)
        
    df_test['fusion_pred'] = fusion_preds
    
    # Check for NaNs in predictions
    if df_test['fusion_pred'].isna().any():
        print("Warning: Fusion model produced NaNs. Dropping them.")
        df_test = df_test.dropna(subset=['fusion_pred'])
        # Also sync y_test
        y_test = df_test[target_col].values.astype(np.float32)
    
    # 5. Calculate Metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    
    mae_tft = mean_absolute_error(y_test, df_test['tft_pred'])
    mae_cat = mean_absolute_error(y_test, df_test['catboost_pred'])
    mae_fusion = mean_absolute_error(y_test, df_test['fusion_pred'])
    
    print("\n" + "="*40)
    print("       MODEL COMPARISON (MAE)       ")
    print("="*40)
    print(f"TFT Model:      {mae_tft:.4f}")
    print(f"CatBoost Model: {mae_cat:.4f}")
    print(f"Fusion Model:   {mae_fusion:.4f}")
    print("-" * 40)
    
    best_base = min(mae_tft, mae_cat)
    improvement = best_base - mae_fusion
    pct_improvement = (improvement / best_base) * 100
    
    if improvement > 0:
        print(f"✅ Fusion Model Improved by: {improvement:.4f} ({pct_improvement:.1f}%)")
    else:
        print(f"⚠️ Fusion Model did NOT improve results.")
    print("="*40)
    
    # Save results
    output_file = os.path.join(FUSION_MODEL_DIR, 'fusion_test_results.csv')
    df_test[['Driver', 'Season', 'Round', 'finish_position', 'tft_pred', 'catboost_pred', 'fusion_pred']].to_csv(output_file, index=False)
    print(f"\nDetailed results saved to {output_file}")

if __name__ == "__main__":
    test_fusion()
