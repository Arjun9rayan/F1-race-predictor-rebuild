from typing import List, Dict, Union, Tuple, Any, Optional
import os
import json
from urllib import request as urllib_request
import fastf1
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# --- CONFIGURATION ---
cache_dir = os.path.join(os.getcwd(), 'f1_cache')
os.makedirs(cache_dir, exist_ok=True)
try:
    fastf1.Cache.enable_cache(cache_dir)
except Exception as e:
    print(f"Warning: Could not enable cache at {cache_dir}. Data download will be slower.\nError: {e}")

YEARS = [2022, 2023, 2024, 2025]
ERGAST_BASE_URL = 'https://api.jolpi.ca/ergast/f1'

REQUIRED_DATASET_COLUMNS = [
    'Season', 'Round', 'RaceName', 'Driver', 'Team', 'grid_position', 'finish_position',
    'status', 'dnf_flag', 'avg_lap_time', 'best_lap_time', 'std_lap_time', 'avg_sector1',
    'avg_sector2', 'avg_sector3', 'total_laps', 'TyreCompound_dominant', 'avg_tyre_life',
    'pit_count', 'avg_air_temp', 'avg_track_temp', 'avg_humidity', 'rainfall_flag'
]


def validate_dataset(df: pd.DataFrame, required_columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Validate the processed race dataset prior to training or inference."""
    required = required_columns or REQUIRED_DATASET_COLUMNS
    if df is None or df.empty:
        raise ValueError('Dataset is empty; no data was loaded.')

    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    duplicate_key_columns = [column for column in ['Season', 'Round', 'RaceName', 'Driver'] if column in df.columns]
    if duplicate_key_columns and df.duplicated(subset=duplicate_key_columns).any():
        duplicate_count = int(df.duplicated(subset=duplicate_key_columns).sum())
        raise ValueError(f"Dataset contains {duplicate_count} duplicate race/driver records.")

    if df['Season'].isna().any() or df['Round'].isna().any():
        raise ValueError('Season or Round values are missing in the dataset.')

    if 'finish_position' in df.columns and df['finish_position'].isna().any():
        raise ValueError('Target column finish_position contains missing values.')

    return df.copy()


def deduplicate_and_sort_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and sort chronologically, preserving a stable ordering."""
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()

    cleaned = df.copy()
    sort_columns = [column for column in ['Season', 'Round', 'RaceName', 'Driver', 'Team'] if column in cleaned.columns]
    if 'Season' in cleaned.columns:
        cleaned['Season'] = pd.to_numeric(cleaned['Season'], errors='coerce')
    if 'Round' in cleaned.columns:
        cleaned['Round'] = pd.to_numeric(cleaned['Round'], errors='coerce')

    key_columns = [column for column in ['Season', 'Round', 'RaceName', 'Driver', 'Team'] if column in cleaned.columns]
    if key_columns:
        cleaned = cleaned.drop_duplicates(subset=key_columns, keep='last')

    if sort_columns:
        cleaned = cleaned.sort_values(sort_columns, kind='mergesort').reset_index(drop=True)
    return cleaned


def save_dataset(df: pd.DataFrame, output_path: str, metadata_path: Optional[str] = None) -> str:
    output_file = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df = deduplicate_and_sort_dataset(validate_dataset(df))
    df.to_csv(output_file, index=False)

    if metadata_path is not None:
        metadata_file = os.path.abspath(metadata_path)
        os.makedirs(os.path.dirname(metadata_file), exist_ok=True)
        with open(metadata_file, 'w', encoding='utf-8') as fh:
            fh.write(datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'))

    return output_file


def load_existing_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    return deduplicate_and_sort_dataset(df)


def parse_ergast_schedule_response(payload: Dict[str, Any]) -> pd.DataFrame:
    """Turn a public Ergast response into the schedule columns expected by FastF1 processing."""
    race_entries = payload.get('MRData', {}).get('RaceTable', {}).get('Races', [])
    if not race_entries:
        return pd.DataFrame(columns=['Season', 'RoundNumber', 'EventName', 'Session5Date', 'EventFormat'])

    rows: List[Dict[str, Any]] = []
    for race in race_entries:
        season = race.get('season')
        round_number = race.get('round')
        race_name = race.get('raceName')
        race_date = race.get('date')
        race_time = race.get('time')

        session5_date = None
        if race_date:
            try:
                raw_time = race_time or '00:00:00'
                session5_date = pd.to_datetime(f"{race_date} {raw_time}", errors='coerce')
            except Exception:
                session5_date = pd.NaT

        rows.append({
            'Season': int(season) if season is not None else pd.NA,
            'RoundNumber': int(round_number) if round_number is not None else pd.NA,
            'EventName': race_name,
            'Session5Date': session5_date,
            'EventFormat': 'race',
        })

    return pd.DataFrame(rows)


def get_public_ergast_schedule(year: int) -> pd.DataFrame:
    """Return the public F1 schedule from a no-login Ergast-compatible mirror when FastF1 is unavailable."""
    url = f'{ERGAST_BASE_URL}/{year}.json'
    try:
        request = urllib_request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib_request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode('utf-8'))
        schedule = parse_ergast_schedule_response(payload)
        if schedule.empty:
            print(f"Public schedule source returned no races for {year}.")
        return schedule
    except Exception as exc:
        print(f"No public schedule available for {year}: {exc}")
        return pd.DataFrame()


def update_dataset(years: Optional[List[int]] = None, output_path: str = 'Data_Collection/f1_dataset.csv', metadata_path: Optional[str] = None) -> pd.DataFrame:
    """Load and merge the existing dataset with newly extracted races without creating duplicates."""
    years = years or YEARS
    output_file = os.path.abspath(output_path)
    existing_df = load_existing_dataset(output_file)
    fresh_df = process_season(years)
    if fresh_df.empty:
        merged = existing_df.copy()
        if merged.empty:
            raise ValueError('No race data was available to update the dataset.')
        print(f"No new race data was available from FastF1 or the public fallback. Keeping the existing dataset ({len(merged)} rows).")
    else:
        merged = pd.concat([existing_df, fresh_df], ignore_index=True) if not existing_df.empty else fresh_df.copy()

    merged = deduplicate_and_sort_dataset(merged)
    validate_dataset(merged)
    save_dataset(merged, output_file, metadata_path or os.path.join(os.path.dirname(output_file), 'last_update.txt'))
    print(f"Dataset updated: {len(merged)} rows saved to {output_file}")
    return merged


def get_track_status_description(status_code: Union[str, int, float]) -> str:
    """Maps FastF1 track status codes to human readable strings."""
    status_map = {
        '1': 'Green',
        '2': 'Yellow',
        '4': 'SC',
        '5': 'Red',
        '6': 'VSC',
        '7': 'VSC Ending'
    }
    if pd.isna(status_code) or status_code == '':
        return 'Green'

    main_code = str(status_code)[-1]
    return status_map.get(main_code, 'Green')


def process_season(years: List[int]) -> pd.DataFrame:
    all_laps_data = []

    for year in years:
        try:
            schedule = fastf1.get_event_schedule(year)
            if schedule is None or schedule.empty:
                raise ValueError(f'FastF1 returned an empty schedule for {year}.')
            current_time = pd.Timestamp.now(tz='UTC')
            completed_races = schedule[
                (schedule['EventFormat'] != 'testing') &
                (schedule['Session5Date'] < current_time + timedelta(days=1))
            ]
        except Exception as e:
            print(f"FastF1 schedule unavailable for {year}: {e}")
            schedule = get_public_ergast_schedule(year)
            if schedule.empty:
                print(f"No fallback schedule is available for {year}; skipping this season.")
                continue

            schedule = schedule.copy()
            if 'Session5Date' in schedule.columns:
                schedule['Session5Date'] = pd.to_datetime(schedule['Session5Date'], errors='coerce')
                completed_races = schedule[schedule['Session5Date'].notna()].copy()
            else:
                completed_races = schedule.copy()

            print(f"Using public schedule fallback for {year} ({len(completed_races)} race(s) identified).")

        if completed_races.empty:
            print(f"No completed races were identified for {year}.")
            continue

        print(f"\nProcessing {len(completed_races)} races for season {year}...")

        for _, event in completed_races.iterrows():
            round_num = event.get('RoundNumber', event.get('round'))
            event_name = event.get('EventName', event.get('raceName'))

            print(f"  > Loading {year} Round {round_num}: {event_name}...")

            try:
                session = fastf1.get_session(year, round_num, 'R')
                session.load(telemetry=False, weather=True, messages=True)
            except Exception as e:
                print(f"    Skipping: Could not load FastF1 session data without an F1 account or valid session cache ({e})")
                print('    Public fallback is available for schedule metadata, but lap-level telemetry is not available without signed-in FastF1 access.')
                continue

            if session.laps.empty:
                print("    Skipping: No lap data found.")
                continue

            laps = session.laps.copy()
            laps['LapStartTime'] = laps['Time'] - laps['LapTime']
            laps.dropna(subset=['LapStartTime'], inplace=True)

            weather = session.weather_data
            if not weather.empty:
                weather['Time'] = pd.to_timedelta(weather['Time'])
                weather = weather.sort_values('Time')
                weather_cols = ['Time', 'AirTemp', 'TrackTemp', 'Humidity', 'Rainfall']
                laps_with_weather = pd.merge_asof(
                    laps.sort_values('LapStartTime'),
                    weather[weather_cols],
                    left_on='LapStartTime',
                    right_on='Time',
                    direction='backward',
                    suffixes=('', '_weather')
                )
            else:
                laps_with_weather = laps.copy()
                laps_with_weather['AirTemp'] = np.nan
                laps_with_weather['TrackTemp'] = np.nan
                laps_with_weather['Humidity'] = np.nan
                laps_with_weather['Rainfall'] = False

            track_status = session.track_status
            if not track_status.empty:
                track_status['Time'] = pd.to_timedelta(track_status['Time'])
                laps_with_status = pd.merge_asof(
                    laps_with_weather.sort_values('LapStartTime'),
                    track_status[['Time', 'Status']].sort_values('Time'),
                    left_on='LapStartTime',
                    right_on='Time',
                    direction='backward',
                    suffixes=('', '_track')
                )
                ts_col = 'Status_track' if 'Status_track' in laps_with_status.columns else 'Status'
                laps_with_status['FlagCondition'] = laps_with_status[ts_col].apply(get_track_status_description)
                laps_with_status = laps_with_status.drop(columns=[ts_col])
                if 'Time_track' in laps_with_status.columns:
                    laps_with_status = laps_with_status.drop(columns=['Time_track'])
            else:
                laps_with_status = laps_with_weather
                laps_with_status['FlagCondition'] = 'Green'

            results = session.results
            result_cols = [
                'DriverNumber', 'BroadcastName', 'TeamName', 'GridPosition',
                'Position', 'Status', 'Points'
            ]
            results_renamed = results[result_cols].rename(columns={'Position': 'FinishPosition'})
            final_df = pd.merge(laps_with_status, results_renamed, on='DriverNumber', how='left')

            final_df['IsPitInLap'] = final_df['PitInTime'].notna()
            final_df['IsPitOutLap'] = final_df['PitOutTime'].notna()
            final_df = final_df.sort_values(['DriverNumber', 'LapNumber'])
            final_df['PitStopCount'] = final_df.groupby('DriverNumber')['IsPitInLap'].cumsum()
            max_laps_per_driver = final_df.groupby('DriverNumber')['LapNumber'].transform('max')
            final_df['isFinalLap'] = final_df['LapNumber'] == max_laps_per_driver
            final_df['IsDNF'] = ~final_df['Status'].isin(['Finished', '+1 Lap', '+2 Laps', '+3 Laps', '+4 Laps', '+5 Laps']) & (final_df['Status'] != 'Disqualified')
            final_df['DidDNFOnLap'] = final_df['IsDNF'] & final_df['isFinalLap']

            output_df = pd.DataFrame({
                'Season': year,
                'Round': round_num,
                'RaceName': event_name,
                'Driver': final_df['BroadcastName'],
                'DriverNumber': final_df['DriverNumber'],
                'Team': final_df['TeamName'],
                'GridPosition': final_df['GridPosition'],
                'FinishPosition': final_df['FinishPosition'],
                'Status': final_df['Status'],
                'IsDNF': final_df['IsDNF'],
                'DidDNFOnLap': final_df['DidDNFOnLap'],
                'LapNumber': final_df['LapNumber'],
                'isFinalLap': final_df['isFinalLap'],
                'LapTime': final_df['LapTime'].dt.total_seconds(),
                'Sector1Time': final_df['Sector1Time'].dt.total_seconds(),
                'Sector2Time': final_df['Sector2Time'].dt.total_seconds(),
                'Sector3Time': final_df['Sector3Time'].dt.total_seconds(),
                'Position': final_df['Position'],
                'TyreCompound': final_df['Compound'],
                'TyreLife': final_df['TyreLife'],
                'PitStopCount': final_df['PitStopCount'],
                'IsPitInLap': final_df['IsPitInLap'],
                'IsPitOutLap': final_df['IsPitOutLap'],
                'AirTemp': final_df['AirTemp'],
                'TrackTemp': final_df['TrackTemp'],
                'Humidity': final_df['Humidity'],
                'Rainfall': final_df['Rainfall'],
                'FlagCondition': final_df['FlagCondition']
            })

            all_laps_data.append(output_df)

    if all_laps_data:
        total_df = pd.concat(all_laps_data, ignore_index=True)
        return total_df
    return pd.DataFrame()


if __name__ == "__main__":
    print("Starting F1 Granular Data Extraction...")
    df_final = update_dataset(years=YEARS, output_path='Data_Collection/f1_dataset.csv', metadata_path='Data_Collection/last_update.txt')
    print(f"\nSUCCESS! Data saved to Data_Collection/f1_dataset.csv")
    print(f"Total Rows: {len(df_final)}")