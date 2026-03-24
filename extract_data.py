import fastf1
import pandas as pd
import os

# 1. Setup caching (CRITICAL for FastF1)
os.makedirs('cache', exist_ok=True)
os.makedirs('data', exist_ok=True)
fastf1.Cache.enable_cache('cache')

def get_latest_race_data(year=2026):
    print(f"Fetching schedule for {year}...")
    schedule = fastf1.get_event_schedule(year)
    
    # Filter for races that have already happened
    past_races = schedule[schedule['EventDate'] < pd.Timestamp.now()]
    if past_races.empty:
        print("No races have occurred yet this year. Defaulting to last race of 2025.")
        latest_round = 24
        year = 2025
    else:
        latest_round = past_races['RoundNumber'].max()

    print(f"Extracting Round {latest_round} of {year}...")
    
    # Load Race Session
    session = fastf1.get_session(year, latest_round, 'R')
    session.load(telemetry=False, weather=False) # Skip heavy telemetry for pace modeling
    
    laps = session.laps
    columns_to_keep = ['Driver', 'LapNumber', 'LapTime', 'Compound', 'TyreLife', 'TrackStatus', 'PitOutTime', 'PitInTime']
    
    clean_laps = laps[columns_to_keep].copy()
    
    output_file = f"data/raw_{year}_R{latest_round}_laps.csv"
    clean_laps.to_csv(output_file, index=False)
    print(f"Success! Saved {len(clean_laps)} laps to {output_file}")
    return output_file

if __name__ == "__main__":
    get_latest_race_data()