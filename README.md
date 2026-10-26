# AphiDetect 🌱🪲

**AphiDetect** is an open-source, low-cost, and reproducible digital phenotyping framework designed to automate the non-destructive quantification and classification of aphids on legumes under controlled conditions. This pipeline then enables a more detailed study of legume-aphid interactions, notably through fitness quantification or behavioral analysis.

## 🚀 Key Features

*   **DIY 360° Phenotyping Booth:** A custom-built, low-cost aluminum profile photography booth utilizing a Foldio360 rotating turntable, LED panels, and a Canon EOS R7 camera. Capture of 360° image sequences (4640 × 6960 pixels) taken every 20°.

<p align="center">
  <img src="docs/phenotyping-booth.png" alt="AphiDetect DIY Phenotyping Booth" width="750"/>
  <br>
  <em>Figure 1: Custom-built 360° phenotyping booth with an example of a point of view .</em>
</p>

*   **Deep Learning Detection:** Utilizes a state-of-the-art **YOLO26l** (Ultralytics) model to detect and classify the pea aphid (*Acyrthosiphon pisum*) into two developmental stages: "Adult" and "Larva". Fine-tuning is performed on 512x512-pixel tiles.

<p align="center">
  <img src="docs/YOLO26l-Inference-Tiles.png" alt="YOLO26l Inference on tiles" width="750"/>
  <br>
  <em>Figure 2: Example of aphid detection (larvae and adults) on tiles using the fine-tuned YOLO26l model.</em>
</p>

*   **Inference on POV:** Post-processing with **Non-Maximum Merging (NMM)** to accurately resolve overlapping predictions and dense spatial aggregations of aphid colonies without duplicate counts.

<p align="center">
  <img src="docs/POV-YOLO26l-Inference.png" alt="YOLO26l Inference on POV" width="750"/>
  <br>
  <em>Figure 3: Example of aphid detection (larvae and adults) on a plant using the fine-tuned post-processed YOLO26l model.</em>
</p>

*   **Explainable AI (XAI):** Integrates **HiResCAM** to ensure the neural network relies on authentic morphological features aligned with expert biological reasoning.

<p align="center">
  <img src="docs/HiResCam-YOLO26l.png" alt="YOLO26l HiResCAM" width="750"/>
  <br>
  <em>Figure 4: HiResCAM on fine-tuned YOLO26l model.</em>
</p>

*   **Whole-Plant Quantification**: Leverages multi-view 360° image series (18 views per plant) aggregated via **Leave-One-Out** (LOO) calibrated **mathematical estimator** to accurately estimate the total aphid population.

<p align="center">
  <img src="docs/Whole-plant-counting.png" alt="Whole plant counting" width="750"/>
  <br>
  <em>Figure 5: Predicted versus ground truth aphid counts on whole plants evaluated using Leave-One-Out cross-validation.</em>
</p>

*   **Spatial Distribution Analysis**: Evaluates insect spatialization and colonization patterns across different plant organs and canopy levels (tiers).

<p align="center">
  <img src="docs/SAM3-YOLO26l-Inference-POV.png" alt="SAM3 YOLO26l POV Inference" width="750"/>
  <br>
  <em>Figure 6: Combined SAM3–YOLO26l approach for plant organ segmentation and aphid detection.</em>
</p>


## 📊 Dataset

The YOLO26l model was fine-tuned on a comprehensive dataset of 1,021 images annotated via CVAT (Computer Vision Annotation Tool). Active learning was employed to streamline the labeling of 14,165 larvae and 1,044 adult annotations.


## ✍️ Authors & Citation

**Océane Gourdin** (Corresponding Author) - *INRAE, IGEPP / LIFAT, University of Tours*
With contributions from Stéphane Jumel, Théo Fabien, Maïwenn Le Floch, Nicolas Labroche, Emmanuel Doumard, Marc Galland, and Nicolas Parisey.

If you use AphiDetect in your research, please cite our associated publication: ...
