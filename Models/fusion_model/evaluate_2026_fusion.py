import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
CATBOOST_TEST_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'catboost_test.csv')
CATBOOST_MODEL_FILE = os.path.join(PROJECT_ROOT, 'Models', 'catboost_model', 'catboost_2026.cbm')
TFT_PREDICTIONS_FILE = os.path.join(SCRIPT_DIR, 'tft_validation_2026.csv')
WEIGHTS_FILE = os.path.join(SCRIPT_DIR, 'fusion_weights.json')
def evaluate_2026_fusion() -> pd.DataFrame:
    with open(WEIGHTS_FILE, encoding='utf-8') as weights_stream:
        weights = json.load(weights_stream)

    catboost_weight = float(weights['catboost_weight'])
    tft_weight = float(weights['tft_weight'])
    if catboost_weight < 0 or tft_weight < 0 or not np.isclose(catboost_weight + tft_weight, 1.0):
        raise ValueError('Fusion weights must be non-negative and sum to 1.')

    catboost_model = CatBoostRegressor()
    catboost_model.load_model(CATBOOST_MODEL_FILE)
    catboost_data = pd.read_csv(CATBOOST_TEST_FILE)
    catboost_features = catboost_model.feature_names_
    missing_features = [name for name in catboost_features if name not in catboost_data.columns]
    if missing_features:
        raise ValueError(f'CatBoost validation data is missing features: {missing_features}')

    catboost_data['Season'] = pd.to_numeric(catboost_data['Season'], errors='raise').astype(int)
    catboost_data['Round'] = pd.to_numeric(catboost_data['Round'], errors='raise').astype(int)
    validation_round = int(catboost_data.loc[catboost_data['Season'] == 2026, 'Round'].max())
    catboost_data = catboost_data[
        (catboost_data['Season'] == 2026) & (catboost_data['Round'] == validation_round)
    ].copy()
    catboost_data = catboost_data.dropna(subset=['finish_position'])
    catboost_data['Driver'] = catboost_data['Driver'].astype(str)
    categorical_features = {
        catboost_features[index] for index in catboost_model.get_cat_feature_indices()
    }
    for column in categorical_features:
        catboost_data[column] = catboost_data[column].fillna('Unknown').astype(str)
    catboost_data['catboost_pred'] = catboost_model.predict(catboost_data[catboost_features])
    catboost_data['Season'] = pd.to_numeric(catboost_data['Season'], errors='raise').astype(int)
    catboost_data['Round'] = pd.to_numeric(catboost_data['Round'], errors='raise').astype(int)

    tft_data = pd.read_csv(TFT_PREDICTIONS_FILE)
    tft_data = tft_data[
        (tft_data['Season'] == 2026) & (tft_data['Round'] == validation_round)
    ].copy()
    tft_data['Driver'] = tft_data['Driver'].astype(str)
    tft_data['Season'] = pd.to_numeric(tft_data['Season'], errors='raise').astype(int)
    tft_data['Round'] = pd.to_numeric(tft_data['Round'], errors='raise').astype(int)
    keys = ['Driver', 'Season', 'Round']
    if catboost_data.duplicated(keys).any() or tft_data.duplicated(keys).any():
        raise ValueError('Validation predictions contain duplicate driver/race keys.')

    predictions = catboost_data[keys + ['finish_position', 'catboost_pred']].merge(
        tft_data[keys + ['tft_pred']], on=keys, how='inner', validate='one_to_one'
    )
    if predictions.empty:
        raise ValueError('No matching classified drivers between CatBoost and TFT validation outputs.')

    predictions['fusion_pred'] = (
        catboost_weight * predictions['catboost_pred']
        + tft_weight * predictions['tft_pred']
    )
    predictions['fusion_rank'] = predictions['fusion_pred'].rank(method='first').astype(int)
    predictions = predictions.sort_values('fusion_rank').reset_index(drop=True)
    output_file = os.path.join(SCRIPT_DIR, f'fusion_validation_2026_round_{validation_round}.csv')
    metrics_file = os.path.join(SCRIPT_DIR, f'fusion_metrics_2026_round_{validation_round}.json')
    predictions.to_csv(output_file, index=False)

    metrics = {
        'season': 2026,
        'round': validation_round,
        'drivers': int(len(predictions)),
        'catboost_weight': catboost_weight,
        'tft_weight': tft_weight,
    }
    for model_name, prediction_column in [
        ('catboost', 'catboost_pred'),
        ('tft', 'tft_pred'),
        ('fusion', 'fusion_pred'),
    ]:
        metrics[f'{model_name}_mae'] = float(
            mean_absolute_error(predictions['finish_position'], predictions[prediction_column])
        )
        metrics[f'{model_name}_rmse'] = float(
            np.sqrt(mean_squared_error(predictions['finish_position'], predictions[prediction_column]))
        )

    with open(metrics_file, 'w', encoding='utf-8') as metrics_stream:
        json.dump(metrics, metrics_stream, indent=2)

    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f'Predictions saved to {output_file}')
    print(f'Metrics saved to {metrics_file}')
    return predictions


if __name__ == '__main__':
    evaluate_2026_fusion()