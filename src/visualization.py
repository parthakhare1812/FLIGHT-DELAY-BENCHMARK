import matplotlib.pyplot as plt
import seaborn as sns

def plot_benchmark_results(rf_time, lgbm_time, rf_mae, lgbm_mae):
    """
    Comparison Bar Charts.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Training Time Comparison
    times = [rf_time, lgbm_time]
    labels = ['Random Forest\n(10% Data)', 'LightGBM\n(100% Data)']
    colors = ['gray', 'orange']
    
    sns.barplot(x=labels, y=times, ax=axes[0], palette=colors)
    axes[0].set_title("Training Time (Lower is Better)")
    axes[0].set_ylabel("Seconds")
    
    # Annotate bars
    for i, v in enumerate(times):
        axes[0].text(i, v + 0.5, f"{v:.1f}s", ha='center', fontweight='bold')

    # 2. Error Comparison (MAE)
    errors = [rf_mae, lgbm_mae]
    
    sns.barplot(x=labels, y=errors, ax=axes[1], palette=colors)
    axes[1].set_title("Mean Absolute Error (Lower is Better)")
    axes[1].set_ylabel("Error (Minutes)")
    
    # Annotate bars
    for i, v in enumerate(errors):
        axes[1].text(i, v + 0.1, f"{v:.2f} mins", ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()