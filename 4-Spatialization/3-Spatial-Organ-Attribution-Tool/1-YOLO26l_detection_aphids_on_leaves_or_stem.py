import os
import glob
import logging
from typing import Dict, List, Any

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class SpatialDetectionAnalyzer:
    """
    Analyzes the spatial distribution of detections (aphids) on plant organs (leaves/stems).
    Handles mask rotation correction and forced attribution using distance transforms.
    """

    def __init__(self, 
                 annotations_dir: str, 
                 masks_dir: str, 
                 images_dir: str, 
                 output_dir: str):
        self.annotations_dir = annotations_dir
        self.masks_dir = masks_dir
        self.images_dir = images_dir
        self.output_dir = output_dir
        self.diagnostic_dir = os.path.join(output_dir, "diagnostic_plots")
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.diagnostic_dir, exist_ok=True)

    def process_all(self) -> None:
        """Runs the spatial analysis pipeline for all images in the dataset."""
        results_data = []
        image_folders = [d for d in os.listdir(self.annotations_dir) 
                         if os.path.isdir(os.path.join(self.annotations_dir, d))]

        for img_name in image_folders:
            logger.info(f"Processing spatial analysis for: {img_name}")
            
            # Path resolution
            paths = self._resolve_paths(img_name)
            if not paths:
                continue

            # Load and rotate masks (correction for SAM3 90° CCW rotation)
            mask_leaves, mask_stems = self._load_and_rotate_masks(paths['leaves'], paths['stems'])
            image = cv2.imread(paths['image'])
            
            if image is None:
                logger.error(f"Could not load image at {paths['image']}")
                continue

            # Pre-calculate distance transforms for forced attribution
            dist_leaves = distance_transform_edt(mask_leaves == 0)
            dist_stems = distance_transform_edt(mask_stems == 0)

            # Analyze detections
            stats, annotated_canvas = self._analyze_annotations(
                paths['annot'], mask_leaves, mask_stems, dist_leaves, dist_stems, image
            )

            # Save diagnostic image
            cv2.imwrite(os.path.join(self.diagnostic_dir, f"diag_{img_name}.jpg"), annotated_canvas)
            
            # Collect data
            results_data.append({
                "image_name": img_name,
                **self._flatten_stats(stats)
            })

        # Export final CSV
        df = pd.DataFrame(results_data)
        df.to_csv(os.path.join(self.output_dir, "spatial_distribution_results.csv"), index=False)
        logger.info(f"Analysis complete. Results saved to {self.output_dir}")

    def _resolve_paths(self, img_name: str) -> Dict[str, str]:
        """Resolves input file paths for a given image name."""
        annot_files = glob.glob(os.path.join(self.annotations_dir, img_name, "final_annotations_*.txt"))
        path_leaves = os.path.join(self.masks_dir, img_name, "data_leaves.npz")
        path_stems = os.path.join(self.masks_dir, img_name, "data_stem.npz")
        img_candidates = glob.glob(os.path.join(self.images_dir, f"{img_name}.*"))

        if not annot_files or not os.path.exists(path_leaves) or not img_candidates:
            logger.warning(f"Missing files for {img_name}. Skipping.")
            return {}

        return {
            'annot': annot_files[0],
            'leaves': path_leaves,
            'stems': path_stems,
            'image': img_candidates[0]
        }

    def _load_and_rotate_masks(self, p_leaves: str, p_stems: str) -> tuple:
        """Loads masks and applies a 90° clockwise rotation to match original images."""
        l_raw = np.load(p_leaves)['merged_mask']
        s_raw = np.load(p_stems)['merged_mask']
        # k=-1 is 90 degrees clockwise
        return np.rot90(l_raw, k=-1), np.rot90(s_raw, k=-1)

    def _analyze_annotations(self, annot_path, m_leaves, m_stems, d_leaves, d_stems, canvas):
        """Iterates over YOLO annotations and attributes each to a plant organ."""
        h, w = m_leaves.shape
        stats = {"Larva": {"Stem": 0, "Leaves": 0}, "Adult": {"Stem": 0, "Leaves": 0}}

        # Create transparent mask overlay for diagnostic
        overlay = np.zeros_like(canvas)
        overlay[m_leaves] = [0, 0, 255]     # Red for Leaves
        overlay[m_stems] = [255, 0, 128]    # Purple for Stems
        cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)

        with open(annot_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 6: continue
                
                label = "Larva" if "Larva" in parts[0] else "Adult"
                x1, y1, x2, y2 = map(int, map(float, parts[2:6]))
                
                # Extract Region of Interest (ROI)
                y_s, y_e, x_s, x_e = max(0, y1), min(h, y2), max(0, x1), min(w, x2)
                roi_l = m_leaves[y_s:y_e, x_s:x_e]
                roi_s = m_stems[y_s:y_e, x_s:x_e]
                
                # Attribution Logic: Majority Pixel count -> Nearest Neighbor
                if np.sum(roi_l) > np.sum(roi_s):
                    loc = "Leaves"
                elif np.sum(roi_s) > 0:
                    loc = "Stem"
                else:
                    # Forced attribution via distance transform at center of bbox
                    cx, cy = min(max((x1 + x2) // 2, 0), w - 1), min(max((y1 + y2) // 2, 0), h - 1)
                    loc = "Leaves" if d_leaves[cy, cx] < d_stems[cy, cx] else "Stem"
                
                stats[label][loc] += 1
                
                # Visual annotation
                color = (0, 255, 255) if loc == "Leaves" else (255, 255, 0)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
                cv2.putText(canvas, f"{label}|{loc}", (x1, y1-10), 0, 0.7, color, 2)

        return stats, canvas

    @staticmethod
    def _flatten_stats(stats: Dict) -> Dict:
        """Converts nested dict to flat CSV-friendly format."""
        return {
            "larvae_stem": stats["Larva"]["Stem"],
            "larvae_leaves": stats["Larva"]["Leaves"],
            "adult_stem": stats["Adult"]["Stem"],
            "adult_leaves": stats["Adult"]["Leaves"]
        }

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    analyzer = SpatialDetectionAnalyzer(
        annotations_dir=os.path.join(BASE_DIR, 'example','annotations'),
        masks_dir=os.path.join(BASE_DIR, 'example','results_sam3'),
        images_dir=os.path.join(BASE_DIR, 'example','images'),
        output_dir=os.path.join(BASE_DIR, 'example', 'results_spatial_detection')
    )
    analyzer.process_all()