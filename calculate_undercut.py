import pandas as pd

print("Starting Strategy Engine: Calculating the Undercut Crossover...")

# 1. Load the stats we calculated safely
try:
    df = pd.read_csv('data/degradation_stats.csv')
except FileNotFoundError:
    print("Error: Could not find data/degradation_stats.csv. Run calculate_degradation.py first.")
    exit()

# 2. Crash-Proof Check: Do we have enough tires?
if len(df) < 2:
    print(f"\n[ABORT] Only {len(df)} tire compound survived the ML filter. We need at least 2 to calculate a pit stop strategy.")
    exit()

# 3. Dynamically assign tires based on Base Pace
# The tire with the lowest base time is naturally the "Softer" / Faster tire.
df = df.sort_values(by='Base_Pace')

fast_tire = df.iloc[0]
slow_tire = df.iloc[-1] # Grabs the last row (the slower, harder tire)

fast_name = fast_tire['Compound']
fast_base = fast_tire['Base_Pace']
fast_deg = fast_tire['Degradation_Per_Lap']

slow_name = slow_tire['Compound']
slow_base = slow_tire['Base_Pace']

# Constant: Time lost getting the new cold tire up to temperature
OUT_LAP_PENALTY = 2.5 

print(f"\n--- MATCHUP: Old {fast_name} vs New {slow_name} ---")

# 4. Check for the Fuel Burn Anomaly
if fast_deg <= 0:
    print(f"\n[WARNING] The {fast_name} degradation is negative ({fast_deg}s/lap).")
    print("Fuel burn (car getting lighter) is outpacing tire wear. The car is getting faster every lap!")
    print("An undercut is mathematically impossible right now. The best strategy is to OVERCUT (stay out longer).")
else:
    # 5. The Real Undercut Math (If deg is positive)
    # Old Tire Pace = fast_base + (fast_deg * Lap)
    # New Tire Pace = slow_base + OUT_LAP_PENALTY
    # Crossover Lap = (slow_base + OUT_LAP_PENALTY - fast_base) / fast_deg
    
    crossover_lap = (slow_base + OUT_LAP_PENALTY - fast_base) / fast_deg
    
    if crossover_lap < 1:
        print("\n[STRATEGY] Pit immediately! The tires are already too far gone.")
    else:
        print(f"\n[STRATEGY] The Undercut Window opens on Lap {int(crossover_lap)}.")
        print(f"By Lap {int(crossover_lap) + 1}, your old {fast_name}s will be slower than a cold, fresh {slow_name} tire.")