# Spatial Organ Attribution Tool (SOAT)

## Overview
SOAT is a Python-based tool designed to map discrete object detections (bounding boxes) onto semantic segmentation masks. It was specifically developed for entomological research to determine whether insects are located on leaves or stems, even when detections fall slightly outside the segmented masks.

It is meant to be run after the YOLO detection pipeline (which produces the annotation `.txt` files) and the SAM3 segmentation notebook (which produces the leaves/stem `.npz` masks).

## Key Features
- **Rotation Correction**: Applies a fixed 90° clockwise rotation to the leaves/stem masks before analysis, to compensate for a known 90° counter-clockwise offset introduced by the upstream SAM3 masks and re-align them with the original image coordinates.
- **Hybrid Attribution Logic** for each detected bounding box:
    1. **Pixel-Majority**: attributed to **Leaves** if the box contains strictly more leaf-mask pixels than stem-mask pixels.
    2. Otherwise, attributed to **Stem** if the box contains at least one stem-mask pixel (this also covers ties between leaf and stem pixel counts).
    3. **Distance-Based fallback**: if the box overlaps neither mask, an Euclidean Distance Transform (EDT) is used to attribute it to whichever organ mask is closest to the box's center.
- **Diagnostic Visualization**: for each image, generates a color-coded overlay (leaves in red, stems in purple) with every detection box drawn in yellow (Leaves) or cyan (Stem) and labeled `{class}|{organ}`.
- Detections are classified as **Larva** if their class label contains the substring `"Larva"`, and as **Adult** otherwise — so the upstream YOLO model's class names must follow that convention for the counts to be meaningful.

## Installation
```bash
git clone https://forge.inrae.fr/demecologie/aphileg-1-phenotyping.git
cd aphileg-1-phenotyping/3-Analyses/Pipeline-sam3-plant-leaves-stem/2-Detection-classification-aphids-on-leaf-or-stem
pip install opencv-python numpy pandas scipy
```

## Usage

### 1. Organize your data

The script expects three inputs, each organized in a per-image subfolder:

```plaintext
Project_Folder/
├── 1-YOLO26l_detection_aphids_on_leaves_or_stem.py
└── example/
    ├── images/
    │   └── image1.jpg                                  # original image (any extension)
    ├── annotations/
    │   └── image1/
    │       └── final_annotations_bounding_boxes_image1.txt   # output of the YOLO tiling pipeline
    └── results_sam3/
        └── image1/
            ├── data_leaves.npz                          # key "merged_mask", output of the SAM3 notebook
            └── data_stem.npz                             # key "merged_mask", output of the SAM3 notebook
```

An image is skipped (with a warning) if its annotation file, image file, or `data_leaves.npz` mask is missing. `data_stem.npz` is expected to exist alongside it.

### 2. Configure the paths

By default the script resolves everything relative to its own location (`BASE_DIR`), using the `example/` layout above. Open `1-YOLO26l_detection_aphids_on_leaves_or_stem.py` and edit the `if __name__ == "__main__":` block to point to your own data if it isn't under `example/`:

```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

analyzer = SpatialDetectionAnalyzer(
    annotations_dir=os.path.join(BASE_DIR, 'example', 'annotations'),
    masks_dir=os.path.join(BASE_DIR, 'example', 'results_sam3'),
    images_dir=os.path.join(BASE_DIR, 'example', 'images'),
    output_dir=os.path.join(BASE_DIR, 'example', 'results_spatial_detection')
)
```

### 3. Run the analysis

Execute the script from your terminal:

```bash
python 1-YOLO26l_detection_aphids_on_leaves_or_stem.py
```

## Output Format

Results are written to `output_dir` (by default `example/results_spatial_detection/`):

- **`spatial_distribution_results.csv`**: one row per processed image, with columns `image_name`, `larvae_stem`, `larvae_leaves`, `adult_stem`, `adult_leaves` — the count of detections attributed to each organ, for each class.
- **`diagnostic_plots/diag_{image_name}.jpg`**: the original image with the leaves/stem masks overlaid (leaves in red, stems in purple) and every detection drawn as a colored, labeled bounding box (yellow = Leaves, cyan = Stem) for manual validation.
