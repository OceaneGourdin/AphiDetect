import os
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import linregress
from sklearn.metrics import mean_squared_error, mean_absolute_error

def generate_regression_plot(csv_path, output_image_path):
    """
    Loads Leave-One-Out predictions, computes statistics, and generates a regression plot.
    """
    # 1. Load CSV file
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"The input CSV file was not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # 2. Explicit selection of the Leave-One-Out column
    optimal_alpha_col = "Preds-alpha-LOO"

    if optimal_alpha_col not in df.columns:
        raise ValueError(f"The column '{optimal_alpha_col}' was not found in the CSV file. "
                         f"Please ensure the pipeline script was executed successfully beforehand.")

    print(f"Selected column for plotting: {optimal_alpha_col}")

    # 3. Data extraction
    x = df["GT"].values
    y = df[optimal_alpha_col].values

    # 4. Compute linear regression and error metrics
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    r_squared = r_value**2

    mae = mean_absolute_error(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))
    
    # Calculate rRMSE
    rrmse_ratio = rmse / np.mean(x) if np.mean(x) != 0 else np.nan

    # 5. Build the plot
    plt.figure(figsize=(9, 7))

    # Scatter plot
    plt.scatter(x, y, color='#1f77b4', alpha=0.8, edgecolors='k', s=50, label='Samples (N = 40)')

    # Plot the linear regression line
    x_range = np.linspace(x.min(), x.max(), 100)
    y_reg = slope * x_range + intercept
    plt.plot(x_range, y_reg, color='red', linestyle='-', linewidth=2, 
             label=f'Regression : $y = {slope:.2f}x + {intercept:.2f}$')

    # Plot the identity line (y = x) for reference
    plt.plot([x.min(), x.max()], [x.min(), x.max()], color='gray', linestyle='--', alpha=0.7,
             label='$y = x$')

    # Customizing axes and title
    plt.title('Comparison of the metric predictions (with LeaveOneOut) with ground truth', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Ground Truth (counting on the tray)', fontsize=12)
    plt.ylabel('Values predicted by the metric with LeaveOneOut', fontsize=12)

    # Format metric display block (all metrics configured with 2 decimal places)
    metrics_text = '\n'.join((
        f'R² = {r_squared:.2f}',
        f'MAE = {mae:.2f}',
        f'rRMSE = {rrmse_ratio:.2f}',
        f'p-value = {p_value:.2e}'
    ))

    props = dict(boxstyle='round,pad=0.5', facecolor='#fff2cc', alpha=0.7, edgecolor='orange')
    plt.gca().text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes, fontsize=11,
                   verticalalignment='top', bbox=props)

    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()

    # --- Save output as PNG ---
    # Create the output directory if it does not exist
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nGraph successfully generated and saved to:\n{output_image_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a regression plot comparing LOO predictions against Ground Truth.")
    parser.add_argument("--input", type=str, default="results/GT-Preds-LeaveOneOut.csv", help="Path to the input results CSV")
    parser.add_argument("--output", type=str, default="results/graphique_regression_LOO.png", help="Path where the output PNG plot will be saved")
    
    args = parser.parse_args()
    
    generate_regression_plot(args.input, args.output)