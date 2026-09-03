import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO


class YOLO26HiResCAM:
    """
    HiResCAM generator targeted at intermediate layers of the YOLO26 Neck
    to highlight fine morphological structures.

    NOTE vs the YOLO11 version: YOLO26 uses an NMS-free, end-to-end head.
    Calling the raw nn.Module directly (self.model(input_tensor), bypassing
    YOLO.predict()) returns a tensor of shape (batch, 300, 6) — 300
    candidate detections, each row [x1, y1, x2, y2, confidence, class_id],
    already decoded to pixel coordinates. This replaces YOLO11's raw
    (batch, 4 + num_classes, num_anchors) anchor-grid output, so the
    score-extraction step in generate_cam() below is rewritten
    accordingly (see that method for details).
    """

    def __init__(self, model_path, target_layer_idx):
        # 1. Load the model
        self.yolo = YOLO(model_path)
        self.model = self.yolo.model.eval()

        self.target_layer_idx = target_layer_idx
        self.activations = None
        self.gradients = None

        # 2. Target the intermediate Neck layer
        if target_layer_idx >= len(self.model.model) or target_layer_idx < -len(self.model.model):
            raise IndexError(
                f"target_layer_idx={target_layer_idx} is out of range for this "
                f"model ({len(self.model.model)} top-level layers). YOLO26's "
                f"architecture differs from YOLO11's — run with --list-layers "
                f"to see the actual layer list before picking an index."
            )
        self.target_layer = self.model.model[target_layer_idx]

        # 3. Register PyTorch Hooks
        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def list_layers(self):
        """Prints the top-level layer indices/types so you can pick a
        valid target_layer_idx for YOLO26's architecture."""
        for i, layer in enumerate(self.model.model):
            print(f"  [{i}] {layer.__class__.__name__}")

    def _save_activations(self, module, input, output):
        """Hook to save the feature map activations during forward pass."""
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        """Hook to save the gradients during backward pass."""
        self.gradients = grad_output[0]

    def preprocess_image(self, img_rgb, target_size=(512, 512)):
        """
        Prepares the image: RGB format (YOLO standard), resizing, and normalization.
        """
        h_orig, w_orig = img_rgb.shape[:2]

        # The image is expected to be in RGB, we only resize it
        img_resized = cv2.resize(img_rgb, target_size)

        # Convert to PyTorch Tensor format (1, 3, H, W) and normalize to [0, 1]
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return tensor, (h_orig, w_orig)

    def generate_cam(self, input_tensor, class_id, conf_threshold=0.25):
        """
        Computes the HiResCAM for the selected class by backpropagating
        from the best detection score to the intermediate layer.
        """
        input_tensor.requires_grad_(True)
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)

        # Process the main output.
        # YOLO26 (NMS-free end-to-end head): shape (1, 300, 6)
        preds = output[0] if isinstance(output, (tuple, list)) else output
        preds = preds.squeeze(0)  # Shape: (300, 6)

        conf = preds[:, 4]
        cls_ids = preds[:, 5]

        # Restrict to detections predicted as the target class
        class_mask = cls_ids == class_id
        if class_mask.sum() == 0:
            # Fall back to the single highest-confidence detection overall
            best_idx = torch.argmax(conf)
        else:
            masked_conf = conf.clone()
            masked_conf[~class_mask] = -1.0
            best_idx = torch.argmax(masked_conf)

        target_score = conf[best_idx]

        # Backward pass from the best detection
        target_score.backward(retain_graph=True)

        # --- HiResCAM Algorithm ---
        cam = self.gradients * self.activations
        cam = torch.sum(cam, dim=1, keepdim=True)
        cam = F.relu(cam)

        # Convert Tensor -> Numpy array
        cam = cam.squeeze().detach().cpu().numpy()

        # Min-Max Normalization
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, target_score.item()

    def overlay_cam(self, cam, img_rgb, alpha=0.6, colormap=cv2.COLORMAP_JET):
        """
        Resizes the heatmap to original dimensions and blends it with the original image.
        """
        h_orig, w_orig = img_rgb.shape[:2]

        cam_resized = cv2.resize(cam, (w_orig, h_orig))
        cam_uint8 = np.uint8(255 * cam_resized)

        heatmap_bgr = cv2.applyColorMap(cam_uint8, colormap)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(img_rgb, alpha, heatmap_rgb, 1 - alpha, 0)
        return overlay


# ==========================================
# Main Execution Block
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Generate HiResCAM for all images in a directory using YOLO26.")

    # Path configurations
    parser.add_argument("-m", "--model-path", type=str, required=True,
                        help="Path to the trained YOLO26 model weights (.pt).")
    parser.add_argument("-i", "--input-dir", type=str, required=True,
                        help="Directory containing the input images.")
    parser.add_argument("-o", "--output-dir", type=str, required=True,
                        help="Directory where the output heatmaps will be saved.")

    # Inference parameters
    parser.add_argument("--class-id", type=int, default=0,
                        help="Target class ID (e.g., 0 = Larva, 1 = Adult). Default: 0.")
    parser.add_argument("--target-layer", type=int, default=15,
                        help="Index of the YOLO26 Neck layer to analyze. Use --list-layers to find the correct index.")
    parser.add_argument("--img-size", type=int, default=512,
                        help="Target image size for YOLO inference (default: 512).")
    parser.add_argument("--conf-threshold", type=float, default=0.25,
                        help="Confidence threshold for internal fallback checks.")
    parser.add_argument("--list-layers", action="store_true",
                        help="Print the model's top-level layer indices/types and exit.")

    args = parser.parse_args()

    # If --list-layers is passed, execute and exit immediately
    if args.list_layers:
        print(f"Loading model from {args.model_path} to list layers...")
        yolo = YOLO(args.model_path)
        for i, layer in enumerate(yolo.model.model):
            print(f"  [{i}] {layer.__class__.__name__}")
        return

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading model and targeting layer {args.target_layer} for morphological analysis...")
    cam_generator = YOLO26HiResCAM(args.model_path, target_layer_idx=args.target_layer)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    image_files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(valid_extensions)]

    if not image_files:
        print(f"No images found in directory: {args.input_dir}")
        return

    print(f"{len(image_files)} image(s) found. Starting processing...\n")

    # Map class IDs to names for cleaner output
    class_names = {0: "Adult", 1: "Larva"}
    class_name = class_names.get(args.class_id, f"Unknown (ID: {args.class_id})")

    for img_name in image_files:
        img_path = os.path.join(args.input_dir, img_name)
        print(f"Processing: {img_name}")

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"Error reading image {img_path}. Skipping.")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        input_tensor, orig_size = cam_generator.preprocess_image(img_rgb, target_size=(args.img_size, args.img_size))

        try:
            cam, max_score = cam_generator.generate_cam(input_tensor, class_id=args.class_id)
        except Exception as e:
            print(f"Error generating CAM for {img_name}: {e}")
            continue

        print(f"  -> Target: {class_name} (ID: {args.class_id}) | Max score: {max_score:.4f}")

        result_overlay = cam_generator.overlay_cam(cam, img_rgb)

        base_name = os.path.splitext(img_name)[0]
        output_filename = os.path.join(
            args.output_dir,
            f"{base_name}_hirescam_layer{args.target_layer}_class{args.class_id}_score_{max_score:.2f}.jpg"
        )

        cv2.imwrite(output_filename, cv2.cvtColor(result_overlay, cv2.COLOR_RGB2BGR))
        print(f"  -> Saved to: '{output_filename}'\n")

    print("Processing completed for all images.")

if __name__ == "__main__":
    main()