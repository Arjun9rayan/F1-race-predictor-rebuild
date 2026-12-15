import pandas as pd
import numpy as np
import os

# Paths
INPUT_FILE = r'Data_Preprocessing/processed_f1_data_2022_2026.csv'
OUTPUT_FILE = r'Data_Preprocessing/driver_race_tft.csv'

def preprocess_for_tft() -> None:
    """Prepares sequential data formatting for the Temporal Fusion Transformer."""
    print(f"Loading data from {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found. Please run aggregation step first.")
    
    df = pd.read_csv(INPUT_FILE)
    
    # Sort by time to ensure correct time_idx generation
    df = df.sort_values(by=['Season', 'Round', 'Driver']).reset_index(drop=True)
    
    print("Generating time indices...")
    # Create time_idx: cumulative count of races per driver
    # This assumes we want a continuous time index for each driver's sequence of races
    df['time_idx'] = df.groupby('Driver').cumcount()
    
    # Create series_id (Driver is already a good identifier, but ensuring it's string)
    df['series_id'] = df['Driver'].astype(str)
    
    # Feature Engineering & Selection
    print("Selecting and transforming features...")
    
    # Target
    # Ensure finish_position is numeric
    df['finish_position'] = pd.to_numeric(df['finish_position'], errors='coerce')
    
    # Static Covariates
    # Team might change, but for a race it's static. 
    # TFT treats static reals/categoricals as things that don't change over time for a series, 
    # OR it can handle slowly changing attributes if modeled correctly. 
    # For now, we'll treat Team as a categorical variable.
    df['Team'] = df['Team'].astype(str)
    
    # Known Future Inputs
    # These are known at the start of the race
    df['grid_position'] = pd.to_numeric(df['grid_position'], errors='coerce').fillna(20) # Fill nan grid with back of grid
    df['Round'] = df['Round'].astype(int)
    df['Season'] = df['Season'].astype(int)
    
    # Observed Past Inputs
    # These are observed during/after the race, used for autoregression or past context
    # We need to handle NaNs for these.
    
    # Fill NaNs with reasonable defaults or forward fill
    # For lap times, if missing (e.g. DNF lap 1), we might fill with max or mean of race
    # Simpler approach: fill with group mean or global max
    
    cols_to_fill_zero = ['pit_count']
    cols_to_fill_false = ['dnf_flag', 'rainfall_flag']
    
    for col in cols_to_fill_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0)
            
    for col in cols_to_fill_false:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)

    # For numeric performance metrics, fill with column mean to avoid breaking model
    # Ideally we'd use more sophisticated imputation, but this suffices for baseline
    numeric_past_cols = ['avg_lap_time', 'best_lap_time', 'avg_tyre_life']
    for col in numeric_past_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    # Select columns for TFT
    tft_columns = [
        'time_idx', 'series_id', # Index
        'finish_position', # Target
        'Driver', 'Team', # Static / Categorical
        'grid_position', 'Round', 'Season', # Known Future
        'avg_lap_time', 'best_lap_time', 'pit_count', 'dnf_flag', 'avg_tyre_life', 'rainfall_flag' # Observed Past
    ]
    
    # Filter to available columns
    available_cols = [c for c in tft_columns if c in df.columns]
    df_tft = df[available_cols]
    
    print(f"Saving processed data to {OUTPUT_FILE}...")
    df_tft.to_csv(OUTPUT_FILE, index=False)
    print("Done.")
    print(f"Shape: {df_tft.shape}")
    print(f"Columns: {df_tft.columns.tolist()}")

if __name__ == "__main__":
    preprocess_for_tft()
