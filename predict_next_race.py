import os
import argparse
import pandas as pd
import json
import subprocess
import sys
import numpy as np
from sklearn.metrics import ndcg_score, mean_squared_error
import math

# Paths
from typing import List, Dict, Union, Tuple, Any, Optional

FUSION_MODEL_DIR = r'Models/fusion_model'
WEIGHTS_FILE = os.path.join(FUSION_MODEL_DIR, 'fusion_weights.json')

def run_script(script_path: str, args: List[str]) -> None:
    """Runs a python script with arguments."""
    cmd = [sys.executable, script_path] + args
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {script_path}:")
        print(result.stderr)
        raise RuntimeError(f"Script {script_path} failed.")
    print(result.stdout)

# Path to data for round lookup
DATA_PATH = r'Data_Preprocessing/processed_f1_data_2022_2026.csv'

def get_round_from_name(season: int, race_name: str) -> Optional[int]:
    if not os.path.exists(DATA_PATH):
        print(f"Warning: Data file not found at {DATA_PATH}. Cannot lookup round number.")
        return None
        
    try:
        df = pd.read_csv(DATA_PATH)
        # Filter by season
        season_races = df[df['Season'] == season][['Round', 'RaceName']].drop_duplicates()
        
        # Normalize input: "Singapore GP" -> "Singapore Grand Prix"
        normalized_input = race_name.lower().replace(" gp", " grand prix")
        
        # 1. Exact match (case insensitive)
        match = season_races[season_races['RaceName'].str.lower() == normalized_input]
        if not match.empty:
            return match.iloc[0]['Round']
            
        # 2. Contains match (Data contains Input)
        match = season_races[season_races['RaceName'].str.lower().str.contains(normalized_input, regex=False)]
        if not match.empty:
            found_name = match.iloc[0]['RaceName']
            found_round = match.iloc[0]['Round']
            print(f"Found race '{found_name}' (Round {found_round}) matching '{race_name}'")
            return found_round

        # 3. Token match (Check if "Singapore" is in the name)
        # Split input into words, filter out common words like "grand", "prix"
        tokens = [w for w in normalized_input.split() if w not in ['grand', 'prix', 'gp']]
        
        if tokens:
            # Check if ANY token is in the race name (e.g. "Singapore")
            # We prioritize the first token as it's usually the location
            first_token = tokens[0]
            match = season_races[season_races['RaceName'].str.lower().str.contains(first_token, regex=False)]
            if not match.empty:
                if len(match) == 1:
                    found_name = match.iloc[0]['RaceName']
                    found_round = match.iloc[0]['Round']
                    print(f"Found race '{found_name}' (Round {found_round}) matching '{race_name}'")
                    return found_round
                else:
                    # Multiple matches (e.g. "Italian" might match "Emilia Romagna" and "Italian"?)
                    # Let's just take the first one but warn
                    found_name = match.iloc[0]['RaceName']
                    found_round = match.iloc[0]['Round']
                    print(f"Found multiple matches for '{first_token}', using '{found_name}' (Round {found_round})")
                    return found_round
            
        print(f"Could not find race '{race_name}' in {season}.")
        print("Available races:")
        print(season_races.sort_values('Round').to_string(index=False))
        return None
        
    except Exception as e:
        print(f"Error looking up round: {e}")
        return None

def calculate_metrics(predicted_df: pd.DataFrame, actual_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculates evaluation metrics: RMSE, Precision@k, Recall@k, nDCG@k for k=5, 10.
    predicted_df: DataFrame with ['Driver', 'PredictedPosition']
    actual_df: DataFrame with ['Driver', 'ActualPosition']
    """
    # Merge predictions with actuals
    merged = pd.merge(predicted_df, actual_df, on='Driver', how='inner')
    
    if merged.empty:
        return {}
        
    # RMSE
    rmse = math.sqrt(mean_squared_error(merged['ActualPosition'], merged['PredictedPosition']))
    
    metrics = {'RMSE': rmse}
    
    # Calculate @k metrics
    for k in [5, 10]:
        # Get Top k Predicted Drivers
        top_k_pred = set(predicted_df.sort_values('PredictedPosition').head(k)['Driver'])
        # Get Top k Actual Drivers
        top_k_actual = set(actual_df.sort_values('ActualPosition').head(k)['Driver'])
        
        intersection = top_k_pred.intersection(top_k_actual)
        count_common = len(intersection)
        
        # Since sets have size k, P@k and R@k have the same count of intersection in numerator,
        # making Precision@k equal Recall@k mathematically.
        precision_k = count_common / k
        precision_k = count_common / k
        
        # Recall@k = (Relevant items in top k) / (Total relevant items)
        # Here "relevant" means "in the top k of actual results"
        # Since we are comparing top-k lists, the denominator is k (assuming at least k drivers exist)
        recall_k = count_common / k 
        
        metrics[f'Precision@{k}'] = precision_k
        metrics[f'Recall@{k}'] = recall_k
        
        # nDCG@k
        # Relevance: 1 / ActualPosition (Higher is better)
        relevance = 1.0 / merged['ActualPosition']
        # Predicted scores: -1 * PredictedPosition (Higher is better)
        scores = -1.0 * merged['PredictedPosition']
        
        try:
            ndcg = ndcg_score([relevance.values], [scores.values], k=k)
        except Exception as e:
            print(f"Error calculating nDCG@{k}: {e}")
            ndcg = np.nan
        
        metrics[f'nDCG@{k}'] = ndcg
    
    return metrics

def predict_next_race(season, round_num=None, race_name="Grand Prix", grid_file=None):
    # Resolve Round Number if not provided
    if round_num is None:
        print(f"Looking up round number for '{race_name}' in {season}...")
        round_num = get_round_from_name(season, race_name)
        if round_num is None:
            raise ValueError("Could not determine round number. Please specify --round or check the race name.")

    print(f"Starting Fusion Prediction for {race_name} ({season} Round {round_num})...")
    
    # Prepare arguments for subprocesses
    tft_args = ["--season", str(season), "--round", str(round_num)]
    cat_args = [str(season), str(round_num), "--race_name", race_name]
    
    if grid_file:
        print(f"Using Custom Grid File: {grid_file}")
        abs_grid_path = os.path.abspath(grid_file)
        tft_args.extend(["--grid_file", abs_grid_path])
        cat_args.extend(["--grid_file", abs_grid_path])
    
    # 1. Run TFT Prediction
    print("\n[1/3] Generating TFT Predictions...")
    tft_script = r'Models/tft_model/predict_tft.py'
    tft_success = False
    try:
        run_script(tft_script, tft_args)
        tft_success = True
    except RuntimeError:
        print("TFT Prediction failed (likely due to missing future data). Falling back to CatBoost only.")
    
    # 2. Run CatBoost Prediction
    print("\n[2/3] Generating CatBoost Predictions...")
    cat_script = r'Models/catboost_model/predict_catboost.py'
    run_script(cat_script, cat_args)
    
    # 3. Fuse Predictions
    print("\n[3/3] Fusing Models...")
    
    # Load configured fusion weights.
    with open(WEIGHTS_FILE, 'r', encoding='utf-8') as weights_file:
        weights = json.load(weights_file)
    w_cat = float(weights['catboost_weight'])
    w_tft = float(weights['tft_weight'])
    if w_cat < 0 or w_tft < 0 or not np.isclose(w_cat + w_tft, 1.0):
        raise ValueError('Fusion weights must be non-negative and sum to 1.')
            
    # If TFT failed, force 100% CatBoost
    if not tft_success:
        print("TFT model unavailable for this race. Using 100% CatBoost.")
        w_cat = 1.0
        w_tft = 0.0
        
    print(f"Fusion Weights: CatBoost={w_cat:.2f}, TFT={w_tft:.2f}")
    
    # Load Prediction Files
    tft_file = f"Models/tft_model/prediction_{season}_round_{round_num}.csv"
    cat_file = f"Models/catboost_model/catboost_prediction_{season}_round_{round_num}.csv"
    
    if not os.path.exists(cat_file):
        raise FileNotFoundError(f"CatBoost output not found at {cat_file}")
        
    df_cat = pd.read_csv(cat_file)
    df_cat = df_cat.rename(columns={'predicted_position': 'catboost_pred'})

    if tft_success and os.path.exists(tft_file):
        df_tft = pd.read_csv(tft_file)
        df_tft = df_tft.rename(columns={'Predicted': 'tft_pred'})
        
        # Merge on Driver
        merged = pd.merge(df_cat, df_tft[['Driver', 'tft_pred']], on='Driver', how='left')
        weighted_prediction = (merged['catboost_pred'] * w_cat) + (merged['tft_pred'] * w_tft)
        merged['fusion_pred'] = weighted_prediction.where(
            merged['tft_pred'].notna(), merged['catboost_pred']
        )
    else:
        # CatBoost Only
        merged = df_cat.copy()
        merged['tft_pred'] = np.nan
        merged['fusion_pred'] = merged['catboost_pred']
    
    # Sort by Fusion Prediction (Ascending)
    final_grid = merged.sort_values('fusion_pred', ascending=True).reset_index(drop=True)
    final_grid['Position'] = final_grid.index + 1
    
    # Display
    print("\n" + "="*50)
    print(f"FINAL PREDICTED GRID: {race_name} {season}")
    print("="*50)
    # Handle missing tft_pred column in display
    cols = ['Position', 'Driver', 'fusion_pred', 'catboost_pred']
    if 'tft_pred' in final_grid.columns:
        cols.append('tft_pred')
        
    print(final_grid[cols].to_string(index=False))
    print("="*50)
    
    # Save
    output_file = f"Models/fusion_prediction_{season}_round_{round_num}.csv"
    final_grid.to_csv(output_file, index=False)
    print(f"\nSaved final prediction to {output_file}")

    # 4. Evaluation (if actual data exists)
    print("\n[4/4] Evaluating Predictions...")
    
    if os.path.exists(DATA_PATH):
        try:
            df_actual = pd.read_csv(DATA_PATH)
            # Filter for this race
            race_actuals = df_actual[(df_actual['Season'] == season) & (df_actual['Round'] == round_num)]
            
            if not race_actuals.empty:
                actual_grid = race_actuals[['Driver', 'finish_position']].rename(columns={'finish_position': 'ActualPosition'})
                
                metrics_list = []
                
                # 1. Fusion Metrics
                fusion_pred = final_grid[['Driver', 'fusion_pred']].rename(columns={'fusion_pred': 'PredictedPosition'})
                m_fusion = calculate_metrics(fusion_pred, actual_grid)
                m_fusion['Model'] = 'Fusion'
                metrics_list.append(m_fusion)
                
                # 2. CatBoost Metrics
                cat_pred = df_cat[['Driver', 'catboost_pred']].rename(columns={'catboost_pred': 'PredictedPosition'})
                m_cat = calculate_metrics(cat_pred, actual_grid)
                m_cat['Model'] = 'CatBoost'
                metrics_list.append(m_cat)
                
                # 3. TFT Metrics
                if tft_success and 'tft_pred' in final_grid.columns:
                    tft_pred = final_grid[['Driver', 'tft_pred']].rename(columns={'tft_pred': 'PredictedPosition'})
                    m_tft = calculate_metrics(tft_pred, actual_grid)
                    m_tft['Model'] = 'TFT'
                    metrics_list.append(m_tft)
                
                # Display Results
                results_df = pd.DataFrame(metrics_list)
                
                # Reorder columns
                cols = ['Model', 'RMSE', 'Precision@5', 'Recall@5', 'nDCG@5', 'Precision@10', 'Recall@10', 'nDCG@10']
                # Ensure columns exist (in case of empty dict)
                for c in cols:
                    if c not in results_df.columns:
                        results_df[c] = np.nan
                
                results_df = results_df[cols]
                
                print("\n" + "="*50)
                print(f"EVALUATION RESULTS: {race_name} {season}")
                print("="*50)
                print(results_df.to_string(index=False))
                print("="*50)
                
                # Save Results
                results_csv = f"Models/results_{season}_round_{round_num}.csv"
                results_df.to_csv(results_csv, index=False)
                print(f"\nSaved evaluation results to {results_csv}")
                
                return results_df
                
            else:
                print(f"No actual results found for {season} Round {round_num} in data. Skipping evaluation.")
                return None
                
        except Exception as e:
            print(f"Error during evaluation: {e}")
            return None
    else:
        print(f"Warning: Data file not found at {DATA_PATH}. Cannot evaluate.")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict F1 Race using Fusion Model")
    parser.add_argument("season", type=int, help="Season year")
    parser.add_argument("round", type=int, nargs='?', help="Round number (Optional if race_name provided)")
    parser.add_argument("--race_name", type=str, default="Grand Prix", help="Name of the race (e.g. 'Singapore GP')")
    parser.add_argument("--grid_file", type=str, help="Path to CSV file with custom grid positions (Driver, Grid)")
    
    args = parser.parse_args()
    
    predict_next_race(args.season, args.round, args.race_name, args.grid_file)
