# YOLO26l Fine-Tuning for Aphid Detection (Adult & Larva)

This folder contains the code used to fine-tune a **YOLO26l** object detection model to identify **aphids** at two life stages — **adult** and **larva** — on close-up images, and to run inference with that model on POV images.

## Contents

| File | Description |
|---|---|
| `1-YOLO26l-Fine-Tuning.ipynb` | Jupyter/Colab notebook used to fine-tune YOLO26l on the aphid dataset, evaluate it, and run inference on held-out test tiles. |
| `2-Inference-on-POV.py` | Standalone script to run the fine-tuned model on large, high-resolution point-of-view (POV) images by tiling them, performing inference tile-by-tile, and reconstructing full-image detections. |

## 1. Fine-tuning notebook (`1-YOLO26l-Fine-Tuning.ipynb`)

### Overview

The notebook fine-tunes a YOLO26l model (pretrained weights `yolo26l.pt`, from [Ultralytics](https://docs.ultralytics.com/)) on a custom 2-class dataset:

- `Larva`
- `Adult`

### Dataset

- Images are organized in the standard Ultralytics YOLO format (`images/train`, `images/val`, `images/test` with corresponding YOLO-format label files), described by a `YOLO26l-P123.yaml` file (`nc=2`, classes `Larva` and `Adult`).
- Images are tiles of size **512×512 px**.
- Dataset split used in this run:
  - **Train:** 3,314 images (172 background-only images)
  - **Validation:** 464 images (22 background-only images)
  - **Test:** 462 images

### Environment / dependencies

- [Ultralytics](https://pypi.org/project/ultralytics/) (`ultralytics` package, tested with version 8.4.112)
- PyTorch (tested with `torch==2.5.1+cu121`)
- [`supervision`](https://github.com/roboflow/supervision)
- `Pillow`, `requests`
- An NVIDIA GPU with CUDA support (training in this run used an NVIDIA RTX 4000 Ada Generation GPU, 20 GB VRAM)

Install the core dependency with:

```bash
pip install ultralytics supervision
```

### Training configuration

Training is launched through the Ultralytics CLI:

```bash
yolo task=detect mode=train model=yolo26l.pt data="path/to/data.yaml" epochs=1000 imgsz=512 plots=True batch=32 patience=100
```

Key parameters:

| Parameter | Value |
|---|---|
| Base model | `yolo26l.pt` (pretrained) |
| Image size | 512 × 512 |
| Batch size | 32 |
| Epochs (max) | 1000 |
| Early stopping patience | 100 epochs |
| Optimizer | Auto (Ultralytics default) |
| Classes | 2 (`Larva`, `Adult`) |

Training stopped early via early stopping after **330 epochs** (best weights obtained at **epoch 230**), for a total training time of about **4.8 hours** on the GPU described above.

### Results

Validation performance of the best checkpoint (`best.pt`) on the validation split:

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| All | 464 | 1,791 | 0.915 | 0.804 | 0.858 | 0.569 |
| Larva | 369 | 1,607 | 0.899 | 0.853 | 0.886 | 0.555 |
| Adult | 145 | 184 | 0.931 | 0.755 | 0.831 | 0.583 |

Trained weights and training artifacts (loss curves, confusion matrix, prediction samples, etc.) are saved under `runs/detect/train/`, with the two checkpoints of interest being:

- `runs/detect/train/weights/best.pt` — best model on validation mAP
- `runs/detect/train/weights/last.pt` — final-epoch model

### Inference on test tiles

The notebook also runs inference of the fine-tuned model on the held-out test set:

```bash
yolo task=detect mode=predict model=path/to/best.pt conf=0.25 source=path/to/Dataset/images/test save=True
```

Predictions (annotated images) are saved to `runs/detect/predict/`.

## 2. Inference on full-resolution images (`2-Inference-on-POV.py`)

Field/POV images are typically much larger than the 512×512 tiles used for training, so this script implements a **tile → detect → merge** pipeline to run the fine-tuned model on full-size images:

1. **Color-space conversion** – converts input images (RGB → BGR) to match OpenCV's expected format.
2. **Tiling** – splits each image into overlapping 512×512 tiles (default overlap: 100 px) so that no aphid near a tile border is missed.
3. **Inference** – runs the fine-tuned YOLO26l model on every tile with a configurable confidence threshold (default: 0.25), and writes raw per-tile detections to text files.
4. **Reconstruction** – maps each tile-level detection back to full-image coordinates, then merges duplicate/overlapping detections coming from overlapping tiles using:
   - IoU-based **non-max merging**,
   - an **inclusion-ratio** criterion for boxes fully or mostly contained in one another,
   - removal of boxes that are fully covered by another box.
5. **Output** – writes final, de-duplicated detections (class, confidence, bounding box) as a `.txt` annotation file for each input image.

### Usage

```bash
python 2-Inference-on-POV.py \
    -i path/to/input_images \
    -o path/to/output_directory \
    -m path/to/best.pt \
    --tile-size 512 \
    --overlap 100
```

**Arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `-i`, `--input` | Yes | — | Directory containing the full-resolution input images. |
| `-o`, `--output` | Yes | — | Directory where annotation files will be saved. |
| `-m`, `--model` | Yes | — | Path to the fine-tuned YOLO model weights (`.pt`). |
| `--tile-size` | No | 512 | Tile size in pixels (should match the training image size). |
| `--overlap` | No | 100 | Overlap between adjacent tiles, in pixels. |

### Output format

For each input image, a file `final_annotations_bounding_boxes_<image_name>.txt` is produced, with one detection per line:

```
<class_name> <confidence> <x1> <y1> <x2> <y2>
```

where coordinates are expressed in the original (full-resolution) image referential.

### Dependencies

```bash
pip install ultralytics opencv-python pillow numpy
```

## Notes

- Both scripts expect a fine-tuned YOLO model (`.pt` file) produced by the training notebook.
- Class names (`Larva`, `Adult`) must match those defined in the dataset's `YOLO26l-P123.yaml` used during training.
- The tiling/merging pipeline in `2-Inference-on-POV.py` is designed for images significantly larger than the training tile size (e.g., full field photographs), and is not needed when running inference directly on 512×512 tiles (see the notebook's own prediction step).
