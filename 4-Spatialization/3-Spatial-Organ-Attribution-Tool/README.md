# Spatial Organ Attribution Tool (SOAT)

## Overview
SOAT is a Python-based tool designed to map discrete object detections (bounding boxes) onto semantic segmentation masks. It was specifically developed for entomological research to determine whether insects are located on leaves or stems, even when detections fall slightly outside the segmented masks.

## Key Features
- **Rotation Correction**: Built-in 90° clockwise/counter-clockwise rotation to align SAM (Segment Anything Model) outputs with original image coordinates.
- **Hybrid Attribution Logic**: 
    1. **Pixel-Majority**: Assigns the object to the organ with the most pixels inside the bounding box.
    2. **Distance-Based**: If the object is in an empty area, it uses an Euclidean Distance Transform (EDT) to find the nearest segmented organ.
- **Diagnostic Visualization**: Generates color-coded overlays (Leaves in Red, Stems in Purple) with annotated detections for manual validation.

## Installation
```bash
git clone https://forge.inrae.fr/demecologie/aphileg-1-phenotyping.git
cd aphileg-1-phenotyping/3-Analyses/Pipeline-sam3-plant-leaves-stem/2-Detection-classification-aphids-on-leaf-or-stem
pip install -r requirements.txt
``` 

## Usage 

### 1. Organize your data

Ensure your input directory follows this structure to allow the script to resolve paths correctly:

- **`/images`**
  Original JPG/PNG files (e.g., `image1.jpg`).

- **`/annotations`**
  YOLO-style text files organized in subfolders (e.g., `annotations/image1/final_annotations_image1.txt`).

- **`/masks`**
  `.npz` files containing binary masks for leaves and stems, also in subfolders (e.g., `masks/image1/data_leaves.npz`).

    
### 2. Configure the paths

Open 2-YOLO11l_detection_aphids_on_leaves_or_stem.py and update the paths in the if __name__ == "__main__": block to match your local environment:

```python
analyzer = SpatialDetectionAnalyzer(
    annotations_dir='path/to/annotations',
    masks_dir='path/to/masks',
    images_dir='path/to/images',
    output_dir='path/to/results'
)
```


### 3. Run the analysis

Execute the script from your terminal:

```bash
python 1-YOLO11l_detection_aphids_on_leaves_or_stem.py
```
