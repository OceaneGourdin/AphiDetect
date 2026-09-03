# HiResCAM for the Fine-Tuned YOLO26l Aphid Detector

This folder contains the code used to generate **HiResCAM** saliency maps for the YOLO26l model fine-tuned to detect aphids (`Adult` / `Larva`, see the [fine-tuning folder](../1-YOLO26l-Fine-Tuning) of this repository). HiResCAM highlights the image regions that most influenced a given detection, which is used here to visualize the fine morphological structures the model relies on to distinguish adults from larvae.

## Contents

| File / folder | Description |
|---|---|
| `hirescam_yolo26.py` | Script that computes and saves HiResCAM heatmap overlays for all images in an input directory. |
| `requirements.txt` | Python dependencies needed to run the script. |
| `example/input/` | Example input image(s) to try the script on. |
| `example/output/` | Corresponding example HiResCAM output(s), for reference. |

## Requirements

```
torch==2.7.1+cu118
ultralytics==8.4.117
```

Install with:

```bash
pip install -r requirements.txt
```

`opencv-python` and `numpy` are also required (used for image I/O and array operations) if not already available in your environment:

```bash
pip install opencv-python numpy
```

A CUDA-capable GPU is recommended but not required — the script runs on whichever device the model/tensors are placed on by default (CPU if no GPU is available).

## Method

The script implements a **HiResCAM** ([Draelos & Carin, 2020](https://arxiv.org/abs/2011.08891)) variant adapted to YOLO26's architecture:

1. **Hooks** are registered on a chosen intermediate layer of the YOLO26 backbone/neck to capture its forward activations and backward gradients.
2. An input image is preprocessed (RGB, resized, normalized to `[0, 1]`) and passed through the raw underlying `nn.Module` (i.e. `model.model(input_tensor)`, bypassing the usual `YOLO.predict()` post-processing).
3. **Important architectural note:** unlike YOLO11's raw anchor-grid output (`(batch, 4 + num_classes, num_anchors)`), YOLO26 uses an **NMS-free, end-to-end head**. Calling the model directly returns a tensor of shape `(batch, 300, 6)` — 300 candidate detections, each already decoded to `[x1, y1, x2, y2, confidence, class_id]` in pixel coordinates. The score-extraction logic in `generate_cam()` is written specifically for this output format.
4. Among the 300 candidate detections, the one with the highest confidence for the requested `class_id` is selected (falling back to the overall highest-confidence detection if none matches that class).
5. A backward pass is run from that detection's confidence score to the target layer, and the HiResCAM map is computed as `ReLU(sum(gradients * activations))`, then min-max normalized.
6. The resulting heatmap is resized to the original image dimensions and blended (JET colormap) over the original image to produce the final overlay.

## Usage

List the model's top-level layers first, to choose a valid `--target-layer` index for YOLO26's architecture (it differs from YOLO11's):

```bash
python hirescam_yolo26.py -m path/to/best.pt -i example/input -o example/output --list-layers
```

Then generate HiResCAM overlays for every image in a directory:

```bash
python hirescam_yolo26.py \
    -m path/to/best.pt \
    -i example/input \
    -o example/output \
    --class-id 0 \
    --target-layer 15 \
    --img-size 512
```

### Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `-m`, `--model-path` | Yes | — | Path to the fine-tuned YOLO26 model weights (`.pt`). |
| `-i`, `--input-dir` | Yes | — | Directory containing the input images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`). |
| `-o`, `--output-dir` | Yes | — | Directory where the heatmap overlays will be saved (created if it doesn't exist). |
| `--class-id` | No | `0` | Target class ID to explain (see class mapping below). |
| `--target-layer` | No | `15` | Index of the YOLO26 layer to analyze. Use `--list-layers` to find a valid index for your model. |
| `--img-size` | No | `512` | Image size used for inference (should generally match the size used during fine-tuning). |
| `--conf-threshold` | No | `0.25` | Confidence threshold used for internal fallback checks. |
| `--list-layers` | No | — | Print the model's top-level layer indices/types and exit (no image processing). |

### Class mapping

The script prints a human-readable class name for logging purposes, using the following mapping:

```python
class_names = {0: "Adult", 1: "Larva"}
```

Double-check that this mapping matches the class order defined in your dataset's `data.yaml` before interpreting the printed labels or the output filenames.

## Output

For each input image, one heatmap overlay is saved as:

```
<image_name>_hirescam_layer<target_layer>_class<class_id>_score_<max_score>.jpg
```

e.g. `aphid_001_hirescam_layer15_class0_score_0.87.jpg`, where `max_score` is the confidence of the detection the CAM was backpropagated from.

The `example/input` and `example/output` folders illustrate this on a sample image: an original image in `example/input`, and its corresponding HiResCAM overlay in `example/output`.

## Notes

- The target layer index is architecture-dependent. Always run `--list-layers` after switching model variants (e.g. YOLO26n/s/m/l/x) or after retraining, as layer indices are not guaranteed to be identical across variants.
- If no detection of the requested `--class-id` is found among the 300 candidate detections, the script falls back to explaining the single highest-confidence detection overall, and logs this via the printed target class/score.
