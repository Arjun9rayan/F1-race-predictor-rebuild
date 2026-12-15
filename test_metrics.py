import pandas as pd
import numpy as np
from predict_next_race import calculate_metrics

def test_metrics() -> None:
    # Create dummy data
    # Actual: Drivers A, B, C, D, E, F, G, H, I, J, K, L (12 drivers)
    # Predicted: Some permutation
    
    drivers = [f"Driver_{i}" for i in range(1, 13)]
    
    # Case 1: Perfect Prediction
    actual_df = pd.DataFrame({
        'Driver': drivers,
        'ActualPosition': range(1, 13)
    })
    
    pred_df_perfect = pd.DataFrame({
        'Driver': drivers,
        'PredictedPosition': range(1, 13)
    })
    
    metrics_perfect = calculate_metrics(pred_df_perfect, actual_df)
    print("Perfect Prediction Metrics:")
    print(metrics_perfect)
    
    # Check if all are 1.0 (except RMSE which should be 0)
    import math
    assert metrics_perfect['RMSE'] == 0.0
    assert metrics_perfect['Precision@5'] == 1.0
    assert metrics_perfect['Recall@5'] == 1.0
    assert math.isclose(metrics_perfect['nDCG@5'], 1.0, rel_tol=1e-9)
    assert metrics_perfect['Precision@10'] == 1.0
    assert metrics_perfect['Recall@10'] == 1.0
    assert math.isclose(metrics_perfect['nDCG@10'], 1.0, rel_tol=1e-9)
    
    # Case 2: Reversed Prediction (Worst case for rank, but same set)
    pred_df_reversed = pd.DataFrame({
        'Driver': drivers[::-1],
        'PredictedPosition': range(1, 13)
    })
    
    metrics_reversed = calculate_metrics(pred_df_reversed, actual_df)
    print("\nReversed Prediction Metrics:")
    print(metrics_reversed)
    
    # Precision/Recall should be low for top k because top k predicted are bottom k actual
    # Top 5 predicted: Driver_12, 11, 10, 9, 8. Actual Top 5: 1, 2, 3, 4, 5. Intersection is empty.
    assert metrics_reversed['Precision@5'] == 0.0
    
    print("\nTest Passed!")

if __name__ == "__main__":
    test_metrics()

# Final format standardizations applied.
