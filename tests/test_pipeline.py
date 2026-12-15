import pandas as pd

from Data_Collection.dataset_get import (
    validate_dataset,
    deduplicate_and_sort_dataset,
    parse_ergast_schedule_response,
)
from Data_Preprocessing.preprocess_catboost import build_chronological_split


def test_dataset_deduplication_and_chronological_sorting():
    df = pd.DataFrame(
        [
            {
                "Season": 2025,
                "Round": 2,
                "RaceName": "Bahrain Grand Prix",
                "Driver": "A ALBON",
                "Team": "Williams",
                "grid_position": 12,
                "finish_position": 11,
                "status": "Finished",
                "dnf_flag": False,
            },
            {
                "Season": 2025,
                "Round": 1,
                "RaceName": "Bahrain Grand Prix",
                "Driver": "A ALBON",
                "Team": "Williams",
                "grid_position": 11,
                "finish_position": 10,
                "status": "Finished",
                "dnf_flag": False,
            },
            {
                "Season": 2025,
                "Round": 1,
                "RaceName": "Bahrain Grand Prix",
                "Driver": "A ALBON",
                "Team": "Williams",
                "grid_position": 11,
                "finish_position": 10,
                "status": "Finished",
                "dnf_flag": False,
            },
            {
                "Season": 2024,
                "Round": 1,
                "RaceName": "Bahrain Grand Prix",
                "Driver": "A ALBON",
                "Team": "Williams",
                "grid_position": 10,
                "finish_position": 9,
                "status": "Finished",
                "dnf_flag": False,
            },
        ]
    )

    cleaned = deduplicate_and_sort_dataset(df)

    assert cleaned["Season"].is_monotonic_increasing
    assert not cleaned.duplicated(subset=["Season", "Round", "Driver"]).any()
    assert list(cleaned["Round"])[:2] == [1, 1]


def test_chronological_split_keeps_future_data_out_of_train_set():
    df = pd.DataFrame(
        [
            {"Driver": "D1", "Season": 2023, "Round": 1, "finish_position": 10, "grid_position": 8},
            {"Driver": "D1", "Season": 2023, "Round": 2, "finish_position": 7, "grid_position": 6},
            {"Driver": "D1", "Season": 2024, "Round": 1, "finish_position": 5, "grid_position": 5},
            {"Driver": "D1", "Season": 2024, "Round": 2, "finish_position": 2, "grid_position": 2},
            {"Driver": "D2", "Season": 2023, "Round": 1, "finish_position": 8, "grid_position": 9},
            {"Driver": "D2", "Season": 2023, "Round": 2, "finish_position": 9, "grid_position": 10},
            {"Driver": "D2", "Season": 2024, "Round": 1, "finish_position": 6, "grid_position": 7},
            {"Driver": "D2", "Season": 2024, "Round": 2, "finish_position": 4, "grid_position": 3},
        ]
    )

    train_df, val_df = build_chronological_split(df, target_col="finish_position", test_ratio=0.5)

    train_seasons = set(train_df["Season"])
    val_seasons = set(val_df["Season"])
    assert train_seasons == {2023}
    assert val_seasons == {2024}
    assert set(train_df["Driver"]) == {"D1", "D2"}
    assert set(val_df["Driver"]) == {"D1", "D2"}


def test_validate_dataset_rejects_missing_required_columns():
    df = pd.DataFrame({"Season": [2025], "Round": [1]})

    try:
        validate_dataset(df)
        assert False, "Expected a ValueError for missing required columns."
    except ValueError:
        pass


def test_parse_ergast_schedule_response_builds_round_metadata():
    payload = {
        "MRData": {
            "RaceTable": {
                "Races": [
                    {
                        "season": "2026",
                        "round": "1",
                        "raceName": "Australian Grand Prix",
                        "date": "2026-03-08",
                        "time": "05:00:00Z",
                    }
                ]
            }
        }
    }

    schedule = parse_ergast_schedule_response(payload)

    assert not schedule.empty
    assert schedule["Season"].tolist() == [2026]
    assert schedule["RoundNumber"].tolist() == [1]
    assert schedule["EventName"].tolist() == ["Australian Grand Prix"]
