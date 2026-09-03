import os
import argparse
import pandas as pd
import numpy as np

def get_max_sums(df_preds, df_gt):
    """
    Extracts the maximum values of the pairs for each sample.
    """
    max_sums = {}
    for dsc in df_gt["Sample"]:
        sep = "_" if "_" in str(dsc) else "-"
        dsc_rows = df_preds[df_preds["Photo"].str.startswith(dsc + sep)]
        sums = []
        for i in range(1, 19):  # Checks from C1 to C18
            patterns = [f"{dsc}{sep}C{i}{sep}1", f"{dsc}{sep}C{i}{sep}2"]
            couple = dsc_rows[dsc_rows["Photo"].isin(patterns)]
            if not couple.empty:
                sums.append(couple["Preds"].sum())
        max_sums[dsc] = max(sums) if sums else 0
    return max_sums

def calculate_metrics(predictions, gt_values):
    """
    Calculates error metrics (MAE, RMSE, rRMSE) from predictions and Ground Truth.
    """
    preds_list, gts_list = [], []
    for dsc, pred in predictions.items():
        if dsc in gt_values:
            preds_list.append(pred)
            gts_list.append(gt_values[dsc])
            
    if not preds_list or not gts_list:
        return np.nan, np.nan, np.nan
        
    preds_arr = np.array(preds_list)
    gts_arr = np.array(gts_list)
    
    mae = np.mean(np.abs(preds_arr - gts_arr))
    rmse = np.sqrt(np.mean((preds_arr - gts_arr) ** 2))
    rrmse = rmse / np.mean(gts_arr) if np.mean(gts_arr) != 0 else np.nan
    return mae, rmse, rrmse

def run_loo_pipeline(preds_path, gt_path, output_path):
    """
    Main pipeline executing the Leave-One-Out (LOO) strategy.
    """
    # 1. Load CSV files
    if not os.path.exists(preds_path) or not os.path.exists(gt_path):
        raise FileNotFoundError("One of the input files (predictions or GT) is missing.")

    df_preds = pd.read_csv(preds_path)
    df_gt = pd.read_csv(gt_path)

    # 2. Extract baseline data
    max_sums = get_max_sums(df_preds, df_gt)
    gt_values = dict(zip(df_gt["Sample"], df_gt["GT"]))

    # List of valid samples (having a prediction > 0)
    valid_dscs = [dsc for dsc in max_sums if max_sums[dsc] > 0 and dsc in gt_values]

    # 3. LEAVE-ONE-OUT (LOO) Strategy
    preds_loo = {}
    alphas_loo_used = {}

    for target_dsc in valid_dscs:
        # Get ratios of all OTHER images
        train_ratios = [
            gt_values[dsc] / max_sums[dsc] 
            for dsc in valid_dscs if dsc != target_dsc
        ]
        
        # Calculate alpha on the N-1 set
        alpha_loo = np.mean(train_ratios) if train_ratios else 1.0
        alphas_loo_used[target_dsc] = alpha_loo
        
        # Predict for the left-out image
        preds_loo[target_dsc] = max_sums[target_dsc] * alpha_loo

    # 4. Evaluate metrics
    mae_loo, rmse_loo, rrmse_loo = calculate_metrics(preds_loo, gt_values)

    # Print results to terminal
    print("-" * 60)
    print("LEAVE-ONE-OUT CROSS-VALIDATION RESULTS")
    print("-" * 60)
    print(f"Mean Alpha used in LOO : {np.mean(list(alphas_loo_used.values())):.4f}")
    print("-" * 60)

    # 5. Save results
    df_gt_preds = df_gt.copy()
    df_gt_preds["Preds-alpha-LOO"] = df_gt_preds["Sample"].apply(lambda dsc: preds_loo.get(dsc, 0))
    df_gt_preds["Alpha-LOO"] = df_gt_preds["Sample"].apply(lambda dsc: alphas_loo_used.get(dsc, np.nan))

    # Create parent directory if it does not exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_gt_preds.to_csv(output_path, index=False)
    print(f"File successfully saved to: {output_path}\n")

if __name__ == "__main__":
    # Use argparse to make paths configurable via command line
    parser = argparse.ArgumentParser(description="Evaluation pipeline for counting via Leave-One-Out approach.")
    parser.add_argument("--preds", type=str, default="data/Preds.csv", help="Path to the predictions CSV")
    parser.add_argument("--gt", type=str, default="data/GT.csv", help="Path to the Ground Truth (GT) CSV")
    parser.add_argument("--output", type=str, default="results/GT-Preds-LeaveOneOut.csv", help="Output path for the final CSV")
    
    args = parser.parse_args()
    
    run_loo_pipeline(args.preds, args.gt, args.output)