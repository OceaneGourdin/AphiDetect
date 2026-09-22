# Tile-Based Large Image Inference Pipeline

## Overview
This folder provides a pipeline for object detection on high-resolution images (e.g., photobooth cabin images). Standard CNNs and YOLO models often struggle with high-res inputs due to memory constraints and small object loss. This tool solves this by implementing:

1.  **Overlapping Tiling**: Slices images into manageable tiles.
2.  **YOLO Inference**: Automated detection across all tiles.
3.  **Spatial Reconstruction**: A custom **Non-Max Merging (NMM)** algorithm that reconciles detections on tile boundaries.

## Installation

```bash
git clone https://forge.inrae.fr/demecologie/aphileg-1-phenotyping.git
cd aphileg-1-phenotyping/3-Analyses/Pipeline-sam3-plant-leaves-stem/1-Inference-YOLO11l
pip install opencv-python numpy pillow ultralytics
```

## Usage

### 1. Organize your data

Only the input images and the model weights need to exist beforehand — the output directory is created automatically if it doesn't exist:

```plaintext
Project_Folder/
├── 1-Inference-on-POV.py    # The main script
├── YOLO26l-P123.pt          # Your model weights
└── example/
    ├── images/
    │   ├── image1.jpg
    │   └── image2.png
    └── annotations/         # Results will be generated here
```

### 2. Run the analysis

The script is a command-line tool: all paths are passed as arguments, nothing needs to be edited inside the file.

```bash
python 1-Inference-on-POV.py \
    --input example/images \
    --output example/annotations \
    --model YOLO26l-P123.pt
```

**Arguments**

| Flag | Short | Required | Default | Description |
|---|---|---|---|---|
| `--input` | `-i` | yes | – | Path to the directory containing input images |
| `--output` | `-o` | yes | – | Path to the output directory for annotations |
| `--model` | `-m` | yes | – | Path to the YOLO model file (`.pt`) |
| `--tile-size` | | no | `512` | Size of each square tile in pixels |
| `--overlap` | | no | `100` | Pixels shared between adjacent tiles |

Example with custom tiling parameters:

```bash
python 1-Inference-on-POV.py -i example/images -o example/annotations -m YOLO26l-P123.pt --tile-size 512 --overlap 100
```

The script tiles each image, runs YOLO inference on every tile, merges overlapping detections back into full-image coordinates, and cleans up all intermediate tiles/predictions automatically (a temporary working folder is created under the output directory during processing and removed at the end).

**Fixed algorithm parameters** (not exposed as CLI arguments — edit the script directly if you need to change them):
- YOLO detection confidence threshold: `0.25`
- Non-Max Merging (NMM) IoU threshold: `0.3`
- Inclusion ratio threshold (small box fully inside a bigger one): `0.7`
- Coverage threshold used when merging overlapping boxes: `0.3`

### 3. Output Format

For each input image `{image_name}`, the results are saved to:

```
{output_dir}/{image_name}/final_annotations_bounding_boxes_{image_name}.txt
```

Each line in the output file follows the format:

```
[Class] [Confidence] [x1] [y1] [x2] [y2]
```

The coordinates (x1, y1, x2, y2) are automatically scaled back to the dimensions of your original high-resolution image, after merging detections that span multiple tiles (Non-Max Merging).
