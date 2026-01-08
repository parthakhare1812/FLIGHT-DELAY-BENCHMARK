from src.data_generator import generate_flight_data
from src.preprocessing import preprocess_for_rf, preprocess_for_lgbm
from src.models import train_rf_benchmark, train_lgbm_benchmark
from src.visualization import plot_benchmark_results
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

def main():
    # 1. Generate 1 Million Rows
    df = generate_flight_data(n_rows=1_000_000)
    
    # Split for final evaluation (using a common test set)
    # We strip 20% for testing both models fairly
    df_train_full, df_test = train_test_split(df, test_size=0.2, random_state=42)
    
    # --- RANDOM FOREST PIPELINE ---
    # Preprocess
    df_rf_train = preprocess_for_rf(df_train_full)
    df_rf_test = preprocess_for_rf(df_test)
    
    # Train (Internally samples 10% to save time)
    rf_model, rf_time = train_rf_benchmark(df_rf_train)
    
    # Evaluate
    X_test_rf = df_rf_test.drop('Arr_Delay', axis=1)
    y_test = df_rf_test['Arr_Delay']
    rf_preds = rf_model.predict(X_test_rf)
    rf_mae = mean_absolute_error(y_test, rf_preds)
    
    # --- LIGHTGBM PIPELINE ---
    # Preprocess
    df_lgbm_train = preprocess_for_lgbm(df_train_full)
    df_lgbm_test = preprocess_for_lgbm(df_test)
    
    # Train (Uses 100% of data)
    lgbm_model, lgbm_time = train_lgbm_benchmark(df_lgbm_train)
    
    # Evaluate
    X_test_lgbm = df_lgbm_test.drop('Arr_Delay', axis=1)
    lgbm_preds = lgbm_model.predict(X_test_lgbm)
    lgbm_mae = mean_absolute_error(y_test, lgbm_preds)
    
    # --- RESULTS ---
    print("\n🏁 FINAL BENCHMARK:")
    print(f"Random Forest (10% Data): {rf_time:.2f}s | MAE: {rf_mae:.2f}")
    print(f"LightGBM      (100% Data): {lgbm_time:.2f}s | MAE: {lgbm_mae:.2f}")
    
    if lgbm_time < rf_time:
        print(f"🚀 LightGBM was {rf_time / lgbm_time:.1f}x FASTER (even though it used 10x more data!)")
    
    # Visualize
    plot_benchmark_results(rf_time, lgbm_time, rf_mae, lgbm_mae)

if __name__ == "__main__":
    main()