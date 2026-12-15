import pandas as pd
import numpy as np
import os

INPUT_FILE = r'Data_Preprocessing/processed_f1_data_2022_2026.csv'
OUTPUT_FILE = r'Data_Preprocessing/catboost_data.csv'


def build_chronological_split(df: pd.DataFrame, target_col: str = 'finish_position', test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by chronology rather than random row order: the latest season(s) become validation."""
    if df.empty:
        raise ValueError('Cannot build a split from an empty dataframe.')

    ordered = df.sort_values(['Season', 'Round', 'Driver'], kind='mergesort').reset_index(drop=True)
    ordered = ordered.dropna(subset=[target_col]).copy()

    if 'Season' not in ordered.columns:
        raise ValueError('A Season column is required for chronological validation.')

    season_order = sorted(ordered['Season'].dropna().unique())
    if len(season_order) < 2:
        raise ValueError('At least two seasons are required to create a chronological split.')

    validation_seasons = season_order[int(len(season_order) * (1 - test_ratio)):]
    train_df = ordered[~ordered['Season'].isin(validation_seasons)].copy()
    val_df = ordered[ordered['Season'].isin(validation_seasons)].copy()

    if train_df.empty or val_df.empty:
        raise ValueError('Chronological split produced an empty train or validation set.')

    return train_df, val_df


def preprocess_catboost() -> None:
    print("Loading data for CatBoost preprocessing...")
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found.")

    df = pd.read_csv(INPUT_FILE)
    df = df.sort_values(by=['Driver', 'Season', 'Round']).reset_index(drop=True)

    print("Engineering Lag Features...")

    obs_features = [
        'avg_lap_time', 'best_lap_time', 'std_lap_time',
        'avg_sector1', 'avg_sector2', 'avg_sector3',
        'avg_tyre_life', 'pit_count',
        'finish_position', 'grid_position'
    ]

    for col in obs_features:
        df[f'prev_{col}'] = df.groupby('Driver')[col].shift(1)

    windows = [3, 5]
    for w in windows:
        for col in ['finish_position', 'grid_position', 'avg_lap_time']:
            df[f'rolling_{w}_{col}'] = df.groupby('Driver')[col].transform(lambda x: x.shift(1).rolling(w).mean())

    df['season_avg_finish'] = df.groupby(['Driver', 'Season'])['finish_position'].transform(
        lambda x: x.shift(1).expanding().mean()
    )

    df['dnf_flag'] = df['dnf_flag'].astype(int)
    df['season_dnf_count'] = df.groupby(['Driver', 'Season'])['dnf_flag'].transform(
        lambda x: x.shift(1).expanding().sum()
    )

    keep_cols = [
        'Driver', 'Season', 'Round', 'RaceName', 'Team',
        'grid_position',
        'avg_air_temp', 'avg_track_temp', 'avg_humidity', 'rainfall_flag',
        'finish_position',
        'dnf_flag'
    ]

    lag_cols = [c for c in df.columns if c.startswith('prev_') or c.startswith('rolling_') or c.startswith('season_')]
    final_df = df[keep_cols + lag_cols]
    final_df = final_df.dropna(subset=['finish_position'])

    train_df, test_df = build_chronological_split(final_df, target_col='finish_position', test_ratio=0.2)
    print(f"Splitting data: Train {train_df.shape}, Test {test_df.shape} (chronological validation)")

    TRAIN_OUTPUT = r'Data_Preprocessing/catboost_train.csv'
    TEST_OUTPUT = r'Data_Preprocessing/catboost_test.csv'

    print(f"Saving train data to {TRAIN_OUTPUT}...")
    train_df.to_csv(TRAIN_OUTPUT, index=False)

    print(f"Saving test data to {TEST_OUTPUT}...")
    test_df.to_csv(TEST_OUTPUT, index=False)

    print("Done.")


if __name__ == "__main__":
    preprocess_catboost()
