import pandas as pd
import numpy as np
import os

def aggregate_laps_to_race(input_path: str, output_path: str) -> None:
    """
    Aggregates lap-by-lap F1 data into race-level data per driver.
    Computes average tire ages, safety flag indicators, and weather values.
    """
    print(f"Reading data from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: File not found at {input_path}")
        return

    print("Data loaded. Starting aggregation...")

    # Ensure required columns exist
    required_columns = [
        'Season', 'Round', 'RaceName', 'Driver', 'Team', 'GridPosition', 'FinishPosition',
        'Status', 'IsDNF', 'LapNumber', 'LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time',
        'TyreCompound', 'TyreLife', 'PitStopCount', 'AirTemp', 'TrackTemp', 'Humidity', 'Rainfall'
    ]
    
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns: {missing_cols}")
        # Proceeding might fail, but let's try to aggregate what we have or error out later if critical

    # Group by Driver and Race (Season, Round)
    # We also include RaceName and Team in grouping to keep them in the output, 
    # assuming they don't change within a race for a driver.
    group_cols = ['Season', 'Round', 'RaceName', 'Driver', 'Team']
    
    # Define aggregation dictionary
    agg_dict = {
        # Race Outcome / Static-ish info
        'GridPosition': 'first',
        'FinishPosition': 'first',
        'Status': 'last', # Status might change, take the final one
        'IsDNF': 'max', # True if any lap says DNF (though usually it's a race level flag)
        
        # Pace
        'LapTime': ['mean', 'min', 'std'],
        'Sector1Time': 'mean',
        'Sector2Time': 'mean',
        'Sector3Time': 'mean',
        'LapNumber': 'max', # Total laps completed
        
        # Tyres & Pits
        'TyreCompound': lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan, # Dominant compound
        'TyreLife': 'mean',
        'PitStopCount': 'max',
        
        # Weather
        'AirTemp': 'mean',
        'TrackTemp': 'mean',
        'Humidity': 'mean',
        'Rainfall': 'max' # Did it rain at all?
    }

    # Perform aggregation
    print("Grouping and aggregating...")
    race_df = df.groupby(group_cols).agg(agg_dict).reset_index()

    # Flatten MultiIndex columns
    new_columns = []
    for col in race_df.columns:
        if isinstance(col, tuple):
            if col[1] == '':
                new_columns.append(col[0])
            elif col[1] == '<lambda>':
                 new_columns.append(f"{col[0]}_dominant")
            else:
                new_columns.append(f"{col[0]}_{col[1]}")
        else:
            new_columns.append(col)
    
    race_df.columns = new_columns

    # Rename specific columns for clarity if needed
    race_df.rename(columns={
        'LapNumber_max': 'total_laps',
        'IsDNF_max': 'dnf_flag',
        'Rainfall_max': 'rainfall_flag',
        'PitStopCount_max': 'pit_count',
        'TyreLife_mean': 'avg_tyre_life',
        'LapTime_mean': 'avg_lap_time',
        'LapTime_min': 'best_lap_time',
        'LapTime_std': 'std_lap_time',
        'Sector1Time_mean': 'avg_sector1',
        'Sector2Time_mean': 'avg_sector2',
        'Sector3Time_mean': 'avg_sector3',
        'AirTemp_mean': 'avg_air_temp',
        'TrackTemp_mean': 'avg_track_temp',
        'Humidity_mean': 'avg_humidity',
        'GridPosition_first': 'grid_position',
        'FinishPosition_first': 'finish_position',
        'Status_last': 'status'
    }, inplace=True)

    # Handle boolean flags to ensure they are 0/1 or boolean
    race_df['dnf_flag'] = race_df['dnf_flag'].astype(bool)
    race_df['rainfall_flag'] = race_df['rainfall_flag'].astype(bool)

    # Save output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Saving aggregated data to {output_path}...")
    race_df.to_csv(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    INPUT_FILE = r"C:\Users\arjun\OneDrive\Desktop\ML\F1-Race-Predictor\Data_Collection\f1_dataset.csv"
    OUTPUT_FILE = r"C:\Users\arjun\OneDrive\Desktop\ML\F1-Race-Predictor\Data_Preprocessing\processed_f1_data.csv"
    
    aggregate_laps_to_race(INPUT_FILE, OUTPUT_FILE)
