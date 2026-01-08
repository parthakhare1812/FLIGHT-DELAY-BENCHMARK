import pandas as pd
import numpy as np

def generate_flight_data(n_rows=1_000_000):
    """
    Generates a massive dataset mimicking US Flight Data.
    n_rows: Default 1 Million to stress-test the algorithms.
    """
    print(f"✈️  Generating {n_rows:,} flight records (this might take a moment)...")
    np.random.seed(42)
    
    # 1. Categorical Features (Airlines & Airports)
    airlines = ['AA', 'DL', 'UA', 'WN', 'B6', 'NK', 'AS', 'F9']
    airports = [f"APT_{i}" for i in range(50)] # 50 Major Airports
    
    # Generate random indices first (much faster than strings)
    airline_idxs = np.random.randint(0, len(airlines), n_rows)
    origin_idxs = np.random.randint(0, len(airports), n_rows)
    dest_idxs = np.random.randint(0, len(airports), n_rows)
    
    # 2. Time Features
    # Scheduled Departure (Minutes from midnight: 0 to 1440)
    sched_dep = np.random.randint(300, 1400, n_rows) # 5 AM to 11 PM
    distance = np.random.randint(100, 3000, n_rows)  # Flight distance in miles
    day_of_week = np.random.randint(1, 8, n_rows)
    month = np.random.randint(1, 13, n_rows)
    
    # 3. Target Generation: Arrival Delay
    # Base delay logic
    delay = np.random.normal(0, 10, n_rows) # Most flights are on time (+/- 10 mins)
    
    # Add Complexity (Interaction Effects)
    # Long flights (Distance > 2000) arriving late at night (Dep > 1200) get delayed
    late_night_long_haul = (distance > 2000) & (sched_dep > 1200)
    delay[late_night_long_haul] += np.random.normal(30, 10, np.sum(late_night_long_haul))
    
    # Specific Airline issues (e.g., Index 5 is a budget carrier with more delays)
    delay[airline_idxs == 5] += np.random.exponential(15, np.sum(airline_idxs == 5))
    
    # Winter delays (Months 1, 2, 12)
    is_winter = np.isin(month, [1, 2, 12])
    delay[is_winter] += np.random.gamma(2, 5, np.sum(is_winter))
    
    # Create DataFrame
    df = pd.DataFrame({
        'Airline': np.array(airlines)[airline_idxs],
        'Origin': np.array(airports)[origin_idxs],
        'Dest': np.array(airports)[dest_idxs],
        'Distance': distance,
        'Sched_Dep_Time': sched_dep,
        'DayOfWeek': day_of_week,
        'Month': month,
        'Arr_Delay': delay
    })
    
    print(f"✅ Dataset Generated. Size in Memory: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    return df