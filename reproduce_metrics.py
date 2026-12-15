import pandas as pd
from predict_next_race import calculate_metrics

def reproduce_suspicious_metrics() -> None:
    # Construct a scenario where P@5 = 0.8 and P@10 = 0.8
    
    # Actual: 1..20
    actual_drivers = [f"D{i}" for i in range(1, 21)]
    actual_df = pd.DataFrame({
        'Driver': actual_drivers,
        'ActualPosition': range(1, 21)
    })
    
    # Predicted:
    # We need Top 5 intersection to be 4.
    # We need Top 10 intersection to be 8.
    
    # Top 5 Actual: D1, D2, D3, D4, D5
    # Top 10 Actual: D1..D10
    
    # Prediction:
    # 1. D1 (Correct)
    # 2. D2 (Correct)
    # 3. D3 (Correct)
    # 4. D4 (Correct)
    # 5. D20 (Wrong - from outside top 10) -> P@5 = 4/5 = 0.8
    
    # 6. D6 (Correct)
    # 7. D7 (Correct)
    # 8. D8 (Correct)
    # 9. D9 (Correct)
    # 10. D19 (Wrong - from outside top 10) -> P@10 = 8/10 = 0.8
    
    pred_drivers = [
        "D1", "D2", "D3", "D4", "D20", # 1-5
        "D6", "D7", "D8", "D9", "D19", # 6-10
        "D11", "D12", "D13", "D14", "D15", # 11-15
        "D16", "D17", "D18", "D5", "D10" # 16-20 (The missing correct ones)
    ]
    
    pred_df = pd.DataFrame({
        'Driver': pred_drivers,
        'PredictedPosition': range(1, 21)
    })
    
    metrics = calculate_metrics(pred_df, actual_df)
    print("Reproduction Metrics:")
    print(metrics)
    
    assert metrics['Precision@5'] == 0.8
    assert metrics['Recall@5'] == 0.8
    assert metrics['Precision@10'] == 0.8
    assert metrics['Recall@10'] == 0.8
    
    print("\nSuccessfully reproduced the 'suspicious' values!")
    print("Explanation:")
    print("1. Precision@k == Recall@k because we compare the Top k Predicted vs Top k Actual.")
    print("   Since both sets have size k, the number of overlapping items is the same for both.")
    print("   Precision = Intersection / k")
    print("   Recall = Intersection / k")
    print("2. P@5 == P@10 == 0.8 is a coincidence where 1 mistake was made in the top 5, and 2 mistakes total in the top 10.")

if __name__ == "__main__":
    reproduce_suspicious_metrics()
