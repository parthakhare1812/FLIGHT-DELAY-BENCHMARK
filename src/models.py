import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train_rf_benchmark(df):
    """
    Trains Random Forest on a SMALL SUBSET (10%) of data.
    """
    # Sample 10% because RF is too slow for 1M rows on standard laptop
    df_sample = df.sample(frac=0.1, random_state=42)
    
    X = df_sample.drop('Arr_Delay', axis=1)
    y = df_sample['Arr_Delay']
    
    print(f"\n🐢 Training Random Forest on 10% data ({len(X)} rows)...")
    start = time.time()
    
    rf = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
    rf.fit(X, y)
    
    end = time.time()
    duration = end - start
    print(f"⏱️  RF Finished in {duration:.2f} seconds.")
    
    return rf, duration

def train_lgbm_benchmark(df):
    """
    Trains LightGBM on FULL DATA (100%).
    """
    X = df.drop('Arr_Delay', axis=1)
    y = df['Arr_Delay']
    
    print(f"\n🐇 Training LightGBM on 100% data ({len(X)} rows)...")
    start = time.time()
    
    # Use 'goss' (Gradient-based One-Side Sampling) for speed
    lgbm = LGBMRegressor(
        n_estimators=200, 
        learning_rate=0.1, 
        boosting_type='goss', 
        n_jobs=-1, 
        random_state=42
    )
    
    lgbm.fit(X, y)
    
    end = time.time()
    duration = end - start
    print(f"⏱️  LightGBM Finished in {duration:.2f} seconds.")
    
    return lgbm, duration