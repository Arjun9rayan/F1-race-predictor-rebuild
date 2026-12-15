import os
import argparse
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from typing import Optional

# Get the directory where the script is located (Models/tft_model)
class TFTPredictor:
    def __init__(self, model_path: Optional[str] = None, input_file: Optional[str] = None) -> None:
        """Loads checkpoint and patches encoders to allow NaN labels."""
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.project_root = os.path.abspath(os.path.join(self.script_dir, '..', '..'))
        
        self.input_file = input_file or os.path.join(self.project_root, 'Data_Preprocessing', 'driver_race_tft.csv')
        self.model_path = model_path or os.path.join(self.script_dir, 'best-model-2026-preus.ckpt')
        
        print(f"Loading TFT model from {self.model_path}...")
        self.model = TemporalFusionTransformer.load_from_checkpoint(self.model_path, weights_only=False)
        
        # Patch encoders
        if "categorical_encoders" in self.model.dataset_parameters:
            for name, encoder in self.model.dataset_parameters["categorical_encoders"].items():
                if hasattr(encoder, "add_nan"):
                    encoder.add_nan = True
                    encoder.warn = True

    def predict_race(self, season: int, round_num: int, grid_file: Optional[str] = None) -> Optional[pd.DataFrame]:
        print(f"Predicting for Season {season}, Round {round_num}...")
        
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"{self.input_file} not found.")
        
        data = pd.read_csv(self.input_file)

        # Apply Custom Grid if provided
        if grid_file:
            print(f"Loading custom grid from {grid_file}...")
            try:
                grid_df = pd.read_csv(grid_file)
                if 'Driver' in grid_df.columns and 'Grid' in grid_df.columns:
                    for _, row in grid_df.iterrows():
                        driver = row['Driver']
                        grid_pos = row['Grid']
                        # Update in main data for the target race
                        mask = (data['Season'] == season) & (data['Round'] == round_num) & (data['Driver'] == driver)
                        if mask.any():
                            data.loc[mask, 'grid_position'] = grid_pos
                    print("Custom grid applied.")
                else:
                    print("Error: Grid file must have 'Driver' and 'Grid' columns.")
            except Exception as e:
                print(f"Error reading grid file: {e}")

        # Ensure correct data types
        data['time_idx'] = data['time_idx'].astype(int)
        data['series_id'] = data['series_id'].astype(str)
        data['finish_position'] = data['finish_position'].astype(float)
        data['dnf_flag'] = data['dnf_flag'].astype(str)
        data['rainfall_flag'] = data['rainfall_flag'].astype(str)
        data['finish_position'] = data['finish_position'].fillna(20.0)

        # Filter for the specific race to ensure we have data
        race_data = data[(data['Season'] == season) & (data['Round'] == round_num)]
        
        if race_data.empty:
            max_season = data['Season'].max()
            
            if season >= max_season:
                print(f"[WARNING] Future race detected ({season} >= {max_season}). Simulating data...")
                
                # 1. Identify active drivers (from custom grid or last race)
                active_drivers = []
                if grid_file:
                    try:
                        grid_df = pd.read_csv(grid_file)
                        active_drivers = grid_df['Driver'].unique()
                    except:
                        active_drivers = []
                
                if len(active_drivers) == 0:
                    # Fall back to the full entry list from the latest completed race.
                    latest_race = data.sort_values(['Season', 'Round']).iloc[-1]
                    active_drivers = data[
                        (data['Season'] == latest_race['Season'])
                        & (data['Round'] == latest_race['Round'])
                    ]['Driver'].unique()
                
                print(f"Simulating for {len(active_drivers)} drivers.")
                
                # 2. Create synthetic rows
                new_rows = []
                last_time_idx = data['time_idx'].max()
                target_time_idx = last_time_idx + 1
                
                for driver in active_drivers:
                    # Get driver's last known state
                    driver_history = data[data['Driver'] == driver]
                    
                    if driver_history.empty:
                        # New driver
                        target_time_idx = data['time_idx'].max() + 1
                        team = "Unknown"
                        series_id = f"{driver}_{season}"
                    else:
                        last_row = driver_history.iloc[-1]
                        target_time_idx = int(last_row['time_idx'] + 1)
                        team = last_row['Team']
                        series_id = last_row['series_id'] 

                    # Create row
                    row = {
                        'time_idx': target_time_idx,
                        'Season': season,
                        'Round': round_num,
                        'Driver': driver,
                        'Team': team,
                        'series_id': series_id,
                        'grid_position': 10.0, 
                        'finish_position': 20.0, 
                        'dnf_flag': '0',
                        'rainfall_flag': '0',
                        'avg_lap_time': data['avg_lap_time'].mean(),
                        'best_lap_time': data['best_lap_time'].mean(),
                        'pit_count': data['pit_count'].mean(),
                        'avg_tyre_life': data['avg_tyre_life'].mean()
                    }
                    new_rows.append(row)
                
                # 3. Append to data
                new_df = pd.DataFrame(new_rows)
                data = pd.concat([data, new_df], ignore_index=True)
                data.reset_index(drop=True, inplace=True)
                
                # Update race_data reference
                race_data = data[(data['Season'] == season) & (data['Round'] == round_num)]
                
            else:
                print(f"No data found for Season {season}, Round {round_num}")
                return None

        print(f"Found {len(race_data)} drivers for this race.")

        series_encoder = self.model.dataset_parameters.get('categorical_encoders', {}).get(
            '__group_id__series_id'
        )
        if series_encoder is not None and hasattr(series_encoder, 'classes_'):
            known_series = set(series_encoder.classes_)
            race_data = race_data[race_data['series_id'].isin(known_series)].copy()
            print(f"TFT can score {len(race_data)} drivers with training history.")
        if race_data.empty:
            print('No drivers in this race have series IDs known to the TFT model.')
            return None
        
        # Get the time_idx for this race
        unique_time_indices = race_data['time_idx'].unique()
        target_time_idx = unique_time_indices[0]
    
        # Filter data per driver
        target_time_map = race_data.set_index('series_id')['time_idx']
        data['target_time_idx'] = data['series_id'].map(target_time_map)
        data = data[data['time_idx'] <= data['target_time_idx']]
        
        print(f"Data filtered per driver. Remaining rows: {len(data)}")
    
        # Recreate dataset parameters
        max_prediction_length = 1
        training_cutoff = data["time_idx"].max() - max_prediction_length
    
        # Create dataset
        validation = TimeSeriesDataSet.from_parameters(
            self.model.dataset_parameters,
            data,
            predict=True,
            stop_randomization=True,
            allow_missing_timesteps=True
        )
        batch_size = 32
        val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size * 10, num_workers=0)
    
        print("Predicting...")
        raw_output = self.model.predict(val_dataloader, return_index=True)
        
        predictions = None
        index = None
    
        if hasattr(raw_output, 'index'):
            index = raw_output.index
            predictions = raw_output.output
        elif isinstance(raw_output, (tuple, list)):
            predictions = raw_output[0]
            if len(raw_output) > 1:
                index = raw_output[1]
        else:
            predictions = raw_output
    
        if index is None:
            print("Error: No index returned from prediction.")
            return None
    
        results_df = index.copy()
        
        # Handle predictions shape
        preds = predictions
        if hasattr(preds, 'numpy'):
            preds = preds.numpy()
        if preds.ndim > 1:
            preds = preds.flatten()
            
        results_df['Predicted'] = preds
        
        # Ensure types for merge
        if 'series_id' in results_df.columns:
            results_df['series_id'] = results_df['series_id'].astype(str)
        results_df['time_idx'] = results_df['time_idx'].astype(int)
    
        # Filter results for our specific race
        cols_to_merge = ['series_id', 'time_idx', 'Driver', 'Team', 'grid_position']
        
        race_predictions = pd.merge(results_df, race_data[cols_to_merge], on=['series_id', 'time_idx'], how='inner')
        
        if race_predictions.empty:
            print("No predictions found matching the specified race time index.")
            return None
    
        # Sort by predicted position
        race_predictions = race_predictions.sort_values('Predicted')
        race_predictions['Rank'] = range(1, len(race_predictions) + 1)
    
        # Save to CSV
        output_file = os.path.join(self.script_dir, f"prediction_{season}_round_{round_num}.csv")
        race_predictions.to_csv(output_file, index=False)
        print(f"Predictions saved to {output_file}")
        
        return race_predictions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict F1 Race Outcome')
    parser.add_argument('--season', type=int, default=2025, help='Season year (default: 2025)')
    parser.add_argument('--round', type=int, required=True, help='Round number')
    parser.add_argument('--grid_file', type=str, help='Path to CSV file with custom grid positions')
    
    args = parser.parse_args()
    
    predictor = TFTPredictor()
    predictor.predict_race(args.season, args.round, args.grid_file)
