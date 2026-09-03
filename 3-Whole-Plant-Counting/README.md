# Whole-Plant Aphid Counting via Leave-One-Out Calibration

This folder contains the method used to estimate the **total number of aphids on a whole plant** from per-tile YOLO26l detection counts (see the [fine-tuning folder](../1-YOLO26l-Fine-Tuning) of this repository), and to validate that estimate against manual ground-truth counts using a **Leave-One-Out (LOO)** cross-validation strategy.

## Rationale

Each plant is photographed as a set of overlapping close-up tiles (e.g. `C1` to `C18`, each with two shots `_1`/`_2`). Because tiles overlap, simply summing raw per-tile detections across all tiles of a plant would double-count aphids visible in more than one tile. Instead, for each plant the method:

1. Retains, for each tile position, only the higher of its two shots (`_1` vs `_2`), then sums these per-position maxima to obtain a **raw predicted sum** for the whole plant.
2. Calibrates this raw sum against the ground truth **counting performed by hand on a tray** (obtained by shaking the plant onto a tray and counting the aphids), via a single scaling factor **alpha**, to correct for the systematic under/over-counting introduced by tiling, overlap and detection errors.
3. Validates this calibration with **Leave-One-Out cross-validation**: alpha is re-estimated on all plants except the one being predicted, so that no plant's ground truth is used to correct its own prediction.

## Contents

| File / folder | Description |
|---|---|
| `1-Inference-Whole-Plante-LOO.py` | Computes the per-plant raw predicted sums, runs the Leave-One-Out calibration, evaluates MAE/RMSE/rRMSE, and saves the combined results table. |
| `2-graph-regresion-LOO.py` | Loads the LOO results table and produces the ground-truth-vs-prediction regression plot. |
| `data/GT.csv` | Ground truth: total aphid count per plant, obtained by manual counting on a tray. |
| `data/Preds.csv` | Raw per-tile YOLO26l predicted counts (one row per photo/tile). |
| `results/GT-Preds-LeaveOneOut.csv` | Output of step 1: ground truth, LOO-calibrated predictions and the alpha used for each plant. |
| `results/graph_regression_LOO.png` | Output of step 2: regression plot of LOO predictions vs. ground truth. |

## Requirements

```bash
pip install pandas numpy matplotlib scipy scikit-learn
```

## Data format

### `data/GT.csv`

One row per plant, with columns:

| Column | Description |
|---|---|
| `Sample` | Plant identifier (e.g. `P1-1`, `P2-1`, ...). |
| `GT` | Ground-truth aphid count for that plant (manual counting on a tray). |

### `data/Preds.csv`

One row per tile photo, with columns:

| Column | Description |
|---|---|
| `Photo` | Tile identifier, following the pattern `<Sample><sep>C<i><sep><1 or 2>` (e.g. `P1-1-C3-1`), where `<sep>` is `_` or `-` depending on the sample, `C<i>` is the tile position (1 to 18), and the trailing `1`/`2` distinguishes the two shots taken at that position. |
| `Preds` | Number of aphids (adults + larvae) detected by YOLO26l on that tile. |

## Usage

### Step 1 — Compute predictions and run the Leave-One-Out calibration

```bash
python 1-Inference-Whole-Plante-LOO.py \
    --preds data/Preds.csv \
    --gt data/GT.csv \
    --output results/GT-Preds-LeaveOneOut.csv
```

For each plant, the script:

- builds the raw predicted sum by taking, for each tile position `C1`...`C18`, the **maximum** of its two shots' predicted counts, and summing these maxima across all positions;
- excludes plants with a zero raw predicted sum or missing ground truth from the LOO evaluation;
- for each remaining plant, computes `alpha` as the **mean ratio `GT / raw_sum`** over all *other* plants, then predicts that plant's count as `raw_sum * alpha`;
- reports the mean alpha used across all LOO folds, and computes MAE, RMSE and rRMSE between LOO predictions and ground truth;
- saves a combined CSV (`results/GT-Preds-LeaveOneOut.csv`) with, for every plant: `Sample`, `GT`, `Preds-alpha-LOO` (the LOO-calibrated prediction) and `Alpha-LOO` (the alpha used for that plant).

### Step 2 — Generate the regression plot

```bash
python 2-graph-regresion-LOO.py \
    --input results/GT-Preds-LeaveOneOut.csv \
    --output results/graph_regression_LOO.png
```

This script reads the `Preds-alpha-LOO` column produced above, fits a linear regression of predictions against ground truth, and plots:

- the individual plant samples (ground truth vs. LOO-calibrated prediction),
- the fitted regression line,
- the identity line `y = x` for reference,
- a text box with R², MAE, rRMSE and the regression p-value.

## Results

On this dataset (N = 40 plants), the Leave-One-Out calibrated predictions achieve:

| Metric | Value |
|---|---|
| R² | 0.88 |
| MAE | 7.58 |
| rRMSE | 0.24 |
| Regression | y = 0.95x + 2.04 |
| p-value | 3.51e-19 |

![LOO regression plot](results/graph_regression_LOO.png)

Predictions closely track the ground truth across the observed range (0–~110 aphids per plant), with a regression slope close to 1 and an intercept close to 0, confirming that a single, LOO-validated calibration factor generalizes well across plants without using each plant's own ground truth.

## Notes

- The `Sample` naming convention (`_` vs `-` separator) is auto-detected per plant based on the character present in its ID.
- `alpha` is intentionally re-estimated for every LOO fold (i.e., it differs slightly from plant to plant, since each fold excludes a different plant) to guarantee that no plant's own ground truth contributes to its own prediction, giving an unbiased estimate of the method's real-world accuracy.
