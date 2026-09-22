# SAM3-Based Plant / Leaves / Stem Segmentation

## Overview
This notebook (`1-inference_SAM3_plant_leaves_stem.ipynb`) performs zero-shot semantic segmentation on plant images using **SAM3** (Segment Anything Model 3) driven by **text prompts**, with no bounding boxes or manual annotation required. For each image it produces three binary masks:

1.  **Plant**: obtained directly from SAM3 using the text prompt `"plant"`.
2.  **Leaves**: obtained directly from SAM3 using the text prompt `"leaves"`, then expanded with a morphological dilation to close small gaps left along the leaf edges.
3.  **Stem**: not detected directly — it is derived by subtracting the leaves mask from the plant mask (`stem = plant AND NOT leaves`).

For every mask, both a visual overlay and the raw mask data are saved, so results can be inspected visually or reloaded for further analysis (e.g. computing leaf area, stem length, spatial statistics).

## Requirements

- Python >= 3.10
- A CUDA-capable GPU (the notebook enables TF32 matmul/cuDNN and runs inference under `torch.autocast("cuda", dtype=torch.bfloat16)`)
- [PyTorch](https://pytorch.org/) with CUDA support
- The `sam3` package (providing `build_sam3_image_model` and `Sam3Processor`), plus its pretrained checkpoint and BPE vocabulary asset
- `numpy`
- `Pillow`
- `scipy`
- `matplotlib`

```bash
pip install numpy Pillow scipy matplotlib torch
# then install sam3 following its own project's instructions
```

## Usage

This is a Jupyter notebook, not a command-line script: the parameters below are set directly in the notebook cells and must be edited before running.

### 1. Organize your data

```plaintext
Project_Folder/
├── 1-inference_SAM3_plant_leaves_stem.ipynb   # The notebook
└── example/
    ├── assets/
    │   └── bpe_simple_vocab_16e6.txt.gz        # SAM3 BPE vocabulary file
    ├── images/
    │   ├── image1.jpg
    │   └── image2.png
    └── results/                                # Results will be generated here
```

### 2. Set the SAM3 assets path
In the initialization cell, point `bpe_path` to your local copy of SAM3's BPE vocabulary file:
```python
bpe_path = "/path/to/example/assets/bpe_simple_vocab_16e6.txt.gz"
```

### 3. Configure input/output and dilation

```python
input_dir = "/path/to/example/images"
output_base_dir = "/path/to/example/results"

# Number of dilation iterations applied to the leaves mask.
# Increase if the mask still misses edges, decrease if it over-expands.
dilation_iterations = 13
```

Input images are read from `input_dir` (`.jpg`/`.jpeg`/`.png`, case-insensitive).

### 4. Run the notebook

Run all cells in order:
1.  **Imports** - loads PyTorch, SAM3, and helper functions.
2.  **Initialization** - loads the SAM3 model/processor (confidence threshold fixed at `0.5`) and defines `input_dir`, `output_base_dir`, `dilation_iterations`, and the mask-extraction/saving helpers.
3.  **Processing loop** - iterates over every image in `input_dir` and generates the plant, leaves, and stem masks.

If no plant mask is found for an image, that image is skipped entirely (no leaves/stem output is produced for it). If no leaves mask is found, the leaves mask is treated as empty, so the entire plant mask is attributed to the stem.

## Output Format

For each input image `{image_name}`, a subfolder is created:

```
{output_base_dir}/{image_name}/
├── plant_red_overlay.jpg     # original image with the plant mask overlaid in red
├── plant_mask_WB.png         # binary plant mask (white = plant, black = background)
├── data_plant.npz            # merged_mask (bool array) + masks (raw per-instance masks)
├── leaves_red_overlay.jpg    # original image with the (dilated) leaves mask overlaid in red
├── leaves_mask_WB.png        # binary leaves mask
├── data_leaves.npz           # merged_mask (bool array, after dilation) + masks (raw, before dilation)
├── stem_red_overlay.jpg      # original image with the stem mask overlaid in red
├── stem_mask_WB.png          # binary stem mask
└── data_stem.npz             # merged_mask (bool array) only - stem has no raw per-instance masks
```

The `.npz` files can be reloaded with `numpy.load(...)` to recover the boolean masks for downstream quantitative analysis.
