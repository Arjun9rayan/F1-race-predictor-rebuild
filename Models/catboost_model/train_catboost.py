import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os
import argparse

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

TRAIN_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'catboost_train.csv')
TEST_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'catboost_test.csv')
MODEL_DIR = SCRIPT_DIR

def train_catboost(tune: bool = False) -> None:
    print("Loading data...")
    if not os.path.exists(TRAIN_FILE) or not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"Train/Test files not found. Please run preprocess_catboost.py first.")
    
    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(TEST_FILE)
    
    print(f"Train set: {train_df.shape}, Validation set: {val_df.shape}")
    
    # Define Features and Target
    target = 'finish_position'
    drop_cols = [target, 'dnf_flag'] # Drop targets
    
    features = [c for c in train_df.columns if c not in drop_cols]
    
    # Identify Categorical Features
    # CatBoost needs indices or names of categorical features
    # We'll treat object columns and integer identifiers as categorical
    cat_features = [
        'Driver', 'Team', 'RaceName', 'Season', 'Round', 'rainfall_flag'
    ]
    # Ensure they are in the feature list
    cat_features = [c for c in cat_features if c in features]

    for column in cat_features:
        train_df[column] = train_df[column].fillna('Unknown').astype(str)
        val_df[column] = val_df[column].fillna('Unknown').astype(str)
    
    print(f"Features: {features}")
    print(f"Categorical Features: {cat_features}")
    
    # Create Pools
    train_pool = Pool(
        data=train_df[features],
        label=train_df[target],
        cat_features=cat_features
    )
    
    val_pool = Pool(
        data=val_df[features],
        label=val_df[target],
        cat_features=cat_features
    )
    
    # Configure MAE metric targeting minimization of actual position error
    params = {}
    params = {
        'iterations': 1000,
        'learning_rate': 0.05,
        'depth': 6,
        'loss_function': 'MAE', # We want to minimize position error
        'eval_metric': 'MAE',
        'random_seed': 42,
        'verbose': 100,
        'early_stopping_rounds': 50
    }
    
    if tune:
        print("\n--- Starting Hyperparameter Tuning (Randomized Search) ---")
        grid = {
            'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2],
            'depth': [4, 6, 8, 10],
            'l2_leaf_reg': [1, 3, 5, 7, 9],
            'iterations': [500, 1000, 1500],
            'random_strength': [1, 2, 5, 10],
            'bagging_temperature': [0, 1, 5]
        }
        
        # Use a separate model instance for tuning
        search_model = CatBoostRegressor(loss_function='MAE', eval_metric='MAE', verbose=False, early_stopping_rounds=50)
        
        # Run randomized search
        search_result = search_model.randomized_search(
            grid,
            X=train_pool,
            y=None,
            cv=3,
            n_iter=20,
            partition_random_seed=42,
            calc_cv_statistics=True,
            search_by_train_test_split=False,
            shuffle=True,
            verbose=True,
            plot=False
        )
        
        print("\nBest Parameters found:")
        print(search_result['params'])
        
        # Update the main params dictionary with the best parameters
        params.update(search_result['params'])
        print("Proceeding to train final model with these parameters...\n")
    
    # Train
    print("Training CatBoost model...")
    model = CatBoostRegressor(**params)
    model.fit(train_pool, eval_set=val_pool)
    
    # Evaluate
    print("Evaluating on Test Set (20%)...")
    preds = model.predict(val_pool)
    
    mae = mean_absolute_error(val_df[target], preds)
    mse = mean_squared_error(val_df[target], preds)
    rmse = np.sqrt(mse)
    
    # Calculate R2 manually or import it
    from sklearn.metrics import r2_score
    r2 = r2_score(val_df[target], preds)
    
    print(f"\n--- Performance Metrics ---")
    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")
    print(f"---------------------------")
    
    # Feature Importance
    print("Feature Importance:")
    importance = model.get_feature_importance(prettified=True)
    print(importance.head(10))
    
    # Save Model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, 'catboost_2026.cbm')
    print(f"Saving model to {model_path}...")
    model.save_model(model_path)
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning')
    args = parser.parse_args()
    
    train_catboost(tune=args.tune)
