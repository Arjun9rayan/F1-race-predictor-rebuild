import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
import os
import argparse
from typing import Optional
# Paths
class CatBoostPredictor:
    def __init__(self, model_path: Optional[str] = None, data_path: Optional[str] = None) -> None:
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.project_root = os.path.abspath(os.path.join(self.script_dir, '..', '..'))
        
        self.model_path = model_path or os.path.join(self.script_dir, 'catboost_2026.cbm')
        self.data_path = data_path or os.path.join(self.project_root, 'Data_Preprocessing', 'processed_f1_data_2022_2026.csv')
        
        # Load Model
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        self.model = CatBoostRegressor()
        self.model.load_model(self.model_path)
        
        # Load History Data
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data not found at {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)

    def predict_race(self, season: int, round_num: int, race_name: str = "Grand Prix", grid_file: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Predicts positions based on historical averages and previous grid."""
        print(f"Predicting for {season} Round {round_num}...")
        
        # Load Custom Grid if provided
        custom_grid = {}
        if grid_file:
            print(f"Loading custom grid from {grid_file}...")
            try:
                grid_df = pd.read_csv(grid_file)
                if 'Driver' in grid_df.columns and 'Grid' in grid_df.columns:
                    custom_grid = dict(zip(grid_df['Driver'], grid_df['Grid']))
                else:
                    print("Error: Grid file must have 'Driver' and 'Grid' columns.")
            except Exception as e:
                print(f"Error reading grid file: {e}")

        # Check if target race exists in history
        target_race_exists = not self.df[(self.df['Season'] == season) & (self.df['Round'] == round_num)].empty
        
        # Work on a copy of the dataframe
        df = self.df.copy()
        
        if target_race_exists:
            print(f"Race found in history. Predicting using actual grid and drivers from that race.")
            
            # If custom grid is provided, we need to overwrite the grid_position in the dataframe
            if custom_grid:
                 print("Overwriting historical grid positions with custom grid...")
                 for driver, grid_pos in custom_grid.items():
                     mask = (df['Season'] == season) & (df['Round'] == round_num) & (df['Driver'] == driver)
                     if mask.any():
                         df.loc[mask, 'grid_position'] = grid_pos
            
            full_df = df
            # We update race name from data if it exists
            race_name = df[(df['Season'] == season) & (df['Round'] == round_num)]['RaceName'].iloc[0]
        else:
            print(f"Race NOT found in history. Simulating future race with latest active drivers.")
            
            # 1. Get list of active drivers
            if custom_grid:
                print(f"Using {len(custom_grid)} drivers from Custom Grid.")
                active_drivers = list(custom_grid.keys())
            else:
                # Get active drivers from the last race in the dataset
                last_race_idx = df.sort_values(['Season', 'Round']).tail(1).index[0]
                last_season = df.loc[last_race_idx, 'Season']
                last_round = df.loc[last_race_idx, 'Round']
                active_drivers = df[(df['Season'] == last_season) & (df['Round'] == last_round)]['Driver'].unique()
                print(f"Using {len(active_drivers)} drivers from {last_season} Round {last_round}.")
            
            # 2. Construct Input DataFrame
            new_rows = []
            for driver in active_drivers:
                # Check if driver exists in history
                driver_history = df[df['Driver'] == driver]
                
                if not driver_history.empty:
                    team = driver_history.iloc[-1]['Team']
                else:
                    print(f"[WARNING] New Driver detected: {driver}. Using default stats.")
                    team = "Unknown"
                
                # Use custom grid if available, else default to 10
                grid_pos = custom_grid.get(driver, 10)
                
                row = {
                    'Season': season,
                    'Round': round_num,
                    'RaceName': race_name,
                    'Driver': driver,
                    'Team': team,
                    'grid_position': grid_pos, 
                    'finish_position': np.nan,
                    'avg_air_temp': 25,
                    'avg_track_temp': 30,
                    'avg_humidity': 60,
                    'rainfall_flag': False,
                    'dnf_flag': 0,
                    'avg_lap_time': 0, 'best_lap_time': 0, 'std_lap_time': 0,
                    'avg_sector1': 0, 'avg_sector2': 0, 'avg_sector3': 0,
                    'avg_tyre_life': 0, 'pit_count': 0
                }
                new_rows.append(row)
                
            new_df = pd.DataFrame(new_rows)
            full_df = pd.concat([df, new_df], ignore_index=True)

        # Sort to ensure correct lag calculation
        full_df = full_df.sort_values(by=['Driver', 'Season', 'Round']).reset_index(drop=True)
        
        # 3. Re-Engineer Features
        print("Engineering features (Lags & Rolling Averages)...")
        
        obs_features = [
            'avg_lap_time', 'best_lap_time', 'std_lap_time',
            'avg_sector1', 'avg_sector2', 'avg_sector3',
            'avg_tyre_life', 'pit_count', 
            'finish_position', 'grid_position'
        ]
        
        for col in obs_features:
            full_df[f'prev_{col}'] = full_df.groupby('Driver')[col].shift(1)
            
        windows = [3, 5]
        for w in windows:
            for col in ['finish_position', 'grid_position', 'avg_lap_time']:
                full_df[f'rolling_{w}_{col}'] = full_df.groupby('Driver')[col].transform(lambda x: x.shift(1).rolling(w).mean())
                
        full_df['season_avg_finish'] = full_df.groupby(['Driver', 'Season'])['finish_position'].transform(
            lambda x: x.shift(1).expanding().mean()
        )
        
        full_df['dnf_flag'] = full_df['dnf_flag'].astype(int)
        full_df['season_dnf_count'] = full_df.groupby(['Driver', 'Season'])['dnf_flag'].transform(
            lambda x: x.shift(1).expanding().sum()
        )
        
        # Select the rows for the TARGET race
        predict_df = full_df[(full_df['Season'] == season) & (full_df['Round'] == round_num)].copy()
        
        if predict_df.empty:
            print("Error: No data found for prediction after processing.")
            return None

        # Features used in training
        features = [
            'Driver', 'Team', 'RaceName', 'Season', 'Round', 'grid_position',
            'avg_air_temp', 'avg_track_temp', 'avg_humidity', 'rainfall_flag',
            'dnf_flag'
        ]
        lag_cols = [c for c in predict_df.columns if c.startswith('prev_') or c.startswith('rolling_') or c.startswith('season_')]
        
        final_features = features + lag_cols

        model_categorical_features = [
            self.model.feature_names_[index]
            for index in self.model.get_cat_feature_indices()
        ]
        for column in model_categorical_features:
            if column in predict_df.columns:
                predict_df[column] = predict_df[column].fillna('Unknown').astype(str)
        
        print(f"Predicting for {len(predict_df)} drivers in {race_name}...")
        
        # Predict
        preds = self.model.predict(predict_df[final_features])
        predict_df['predicted_position'] = preds
        
        # Sort by predicted position
        result = predict_df[['Driver', 'Team', 'predicted_position']].sort_values('predicted_position')
        result['predicted_rank'] = range(1, len(result) + 1)
        
        out_file = os.path.join(self.script_dir, f"catboost_prediction_{season}_round_{round_num}.csv")
        print(f"Saving full results to {out_file}")
        result.to_csv(out_file, index=False)
        
        return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict F1 Race Outcome using CatBoost")
    parser.add_argument("season", type=int, help="Season year (e.g., 2025)")
    parser.add_argument("round", type=int, help="Round number (e.g., 23)")
    parser.add_argument("--race_name", type=str, default="Grand Prix", help="Name of the race (optional)")
    parser.add_argument("--grid_file", type=str, help="Path to CSV file with custom grid positions")
    
    args = parser.parse_args()
    
    predictor = CatBoostPredictor()
    predictor.predict_race(args.season, args.round, args.race_name, args.grid_file)
