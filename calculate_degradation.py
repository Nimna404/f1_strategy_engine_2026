import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import glob

print("Starting Core Analytics: Machine Learning Tire Degradation...")

# 1. Find the latest raw data file
files = glob.glob('data/raw_*_laps.csv')
if not files:
    raise FileNotFoundError("No raw data found. Run extract_data.py first.")
latest_file = max(files)
df = pd.read_csv(latest_file)

# 2. Clean the Data (Filter anomalies)
df = df.dropna(subset=['LapTime', 'Compound'])
df = df[df['PitOutTime'].isna() & df['PitInTime'].isna()] # No pit laps
df['TrackStatus'] = df['TrackStatus'].astype(str)
df = df[df['TrackStatus'].str.contains('1')] # Normal racing conditions ONLY

# Convert LapTime to pure seconds
df['LapTime_td'] = pd.to_timedelta(df['LapTime'])
df['LapTime_Seconds'] = df['LapTime_td'].dt.total_seconds()

# Remove massive outliers (e.g., driver makes a mistake and loses 5 seconds)
mean_pace = df['LapTime_Seconds'].mean()
std_pace = df['LapTime_Seconds'].std()
df = df[(df['LapTime_Seconds'] <= mean_pace + (1.5 * std_pace))]

# 3. Calculate Degradation using scikit-learn
compounds = df['Compound'].unique()
deg_stats = []

for compound in compounds:
    compound_data = df[df['Compound'] == compound]
    if len(compound_data) < 20: # Need enough data points for an accurate regression
        continue
        
    X = compound_data[['TyreLife']].values
    y = compound_data['LapTime_Seconds'].values
    
    model = LinearRegression()
    model.fit(X, y)
    
    # y = mx + b
    deg_per_lap = model.coef_[0]  # The slope (m)
    base_pace = model.intercept_  # The y-intercept (b)
    
    deg_stats.append({
        'Compound': compound,
        'Degradation_Per_Lap': round(deg_per_lap, 3),
        'Base_Pace': round(base_pace, 3),
        'Data_Points': len(compound_data)
    })

# 4. Save the mathematical truth
deg_df = pd.DataFrame(deg_stats)
print("\nREAL Tire Degradation Stats (Seconds lost per lap):")
print(deg_df.to_string(index=False))

deg_df.to_csv('data/degradation_stats.csv', index=False)
print("\n✅ ML Math complete! Strategy stats saved to data/degradation_stats.csv")