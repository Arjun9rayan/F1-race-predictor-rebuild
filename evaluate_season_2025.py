import pandas as pd
import os
import sys
import numpy as np

# Add paths for imports
sys.path.append(os.path.join(os.getcwd(), 'Models', 'tft_model'))
sys.path.append(os.path.join(os.getcwd(), 'Models', 'catboost_model'))

from predict_tft import TFTPredictor
from predict_catboost import CatBoostPredictor
from predict_next_race import calculate_metrics

def evaluate_season_2025() -> None:
    season = 2025
    start_round = 13
    end_round = 23
    
    print(f"Starting Optimized Batch Evaluation for {season} Rounds {start_round}-{end_round}")
    
    # Initialize Predictors ONCE
    print("\nInitializing Models...")
    try:
        tft_predictor = TFTPredictor()
        cat_predictor = CatBoostPredictor()
        print("Models initialized successfully.")
    except Exception as e:
        print(f"Error initializing models: {e}")
        return

    # Load Actual Data for Evaluation
    data_path = 'Data_Preprocessing/processed_f1_data.csv'
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}")
        return
    
    full_data = pd.read_csv(data_path)
    
    all_results = []
    
    for round_num in range(start_round, end_round + 1):
        print(f"\nProcessing Round {round_num}...")
        try:
            # 1. Run Predictions
            tft_results = tft_predictor.predict_race(season, round_num)
            cat_results = cat_predictor.predict_race(season, round_num)
            
            # 2. Fusion Logic
            # Merge on Driver (and Team/Grid if available, but Driver is key)
            # CatBoost results have: Driver, Team, predicted_position, predicted_rank
            # TFT results have: Driver, Team, Predicted, Rank (Predicted is the score)
            
            if tft_results is None or tft_results.empty:
                print("TFT prediction failed. Using 100% CatBoost.")
                fusion_df = cat_results.copy()
                fusion_df['Fusion_Score'] = fusion_df['predicted_position']
            elif cat_results is None or cat_results.empty:
                print("CatBoost prediction failed. Using 100% TFT.")
                fusion_df = tft_results.copy()
                fusion_df['Fusion_Score'] = fusion_df['Predicted']
            else:
                # Merge
                # Rename columns for clarity
                tft_renamed = tft_results[['Driver', 'Predicted']].rename(columns={'Predicted': 'TFT_Pred'})
                cat_renamed = cat_results[['Driver', 'predicted_position']].rename(columns={'predicted_position': 'Cat_Pred'})
                
                merged = pd.merge(cat_renamed, tft_renamed, on='Driver', how='outer')
                
                # Handle missing predictions (if a driver is in one but not other)
                # Fill with max rank or similar? Or just drop?
                # For now, let's fill NaNs with 20.0 (last place)
                merged['TFT_Pred'] = merged['TFT_Pred'].fillna(20.0)
                merged['Cat_Pred'] = merged['Cat_Pred'].fillna(20.0)
                
                # Weighted Average: 0.75 Cat + 0.25 TFT
                merged['Fusion_Score'] = 0.75 * merged['Cat_Pred'] + 0.25 * merged['TFT_Pred']
                
                fusion_df = merged.sort_values('Fusion_Score')
                fusion_df['PredictedPosition'] = range(1, len(fusion_df) + 1)
                
            # 3. Evaluation
            # Get Actual Results
            actual_race = full_data[(full_data['Season'] == season) & (full_data['Round'] == round_num)]
            
            if actual_race.empty:
                print(f"No actual data for Round {round_num}. Skipping evaluation.")
                continue
                
            actual_df = actual_race[['Driver', 'finish_position']].rename(columns={'finish_position': 'ActualPosition'})
            
            # Prepare Prediction DF for calculate_metrics
            # calculate_metrics expects 'Driver' and 'PredictedPosition'
            if 'PredictedPosition' not in fusion_df.columns:
                 fusion_df = fusion_df.sort_values('Fusion_Score')
                 fusion_df['PredictedPosition'] = range(1, len(fusion_df) + 1)
            
            metrics = calculate_metrics(fusion_df, actual_df)
            
            if metrics:
                metrics['Season'] = season
                metrics['Round'] = round_num
                metrics['Model'] = 'Fusion'
                all_results.append(metrics)
                print(f"Metrics: {metrics}")
            
        except Exception as e:
            # Gracefully log loop execution errors without disrupting sequence
            print(f"Failed to process Round {round_num}: {e}")
            import traceback
            traceback.print_exc()
            
    if not all_results:
        print("No results collected.")
        return
        
    # Save All Results
    results_df = pd.DataFrame(all_results)
    
    output_dir = "Models"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    all_results_path = os.path.join(output_dir, "all_results_2025.csv")
    results_df.to_csv(all_results_path, index=False)
    print(f"\nSaved all results to {all_results_path}")
    
    # Calculate Averages
    numeric_cols = ['RMSE', 'Precision@5', 'Recall@5', 'nDCG@5', 'Precision@10', 'Recall@10', 'nDCG@10']
    avg_df = results_df.groupby('Model')[numeric_cols].mean().reset_index()
    
    avg_results_path = os.path.join(output_dir, "average_metrics_2025.csv")
    avg_df.to_csv(avg_results_path, index=False)
    print(f"Saved average metrics to {avg_results_path}")
    
    print("\nAverage Metrics:")
    print(avg_df.to_string(index=False))

if __name__ == "__main__":
    evaluate_season_2025()
