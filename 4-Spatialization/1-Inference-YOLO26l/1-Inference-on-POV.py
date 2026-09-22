import cv2
import os
import numpy as np
from PIL import Image
from collections import defaultdict
from ultralytics import YOLO
import math
import shutil
import argparse

class ImageProcessor:
    @staticmethod
    def create_directory(directory_path):
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)

    @staticmethod
    def convert_color_space(source_folder, destination_folder, conversion_code):
        ImageProcessor.create_directory(destination_folder)
        for filename in os.listdir(source_folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                source_path = os.path.join(source_folder, filename)
                image = cv2.imread(source_path)
                if image is not None:
                    converted_image = cv2.cvtColor(image, conversion_code)
                    destination_path = os.path.join(destination_folder, filename)
                    cv2.imwrite(destination_path, converted_image)
                else:
                    print(f"Failed to load image: {filename}")

    @staticmethod
    def get_image_dimensions(image_path):
        with Image.open(image_path) as img:
            return img.size

    @staticmethod
    def calculate_tile_grid(image_width, image_height, tile_size, overlap):
        effective_tile_size = tile_size - overlap
        num_tiles_width = math.ceil((image_width - overlap) / effective_tile_size)
        num_tiles_height = math.ceil((image_height - overlap) / effective_tile_size)
        return num_tiles_width, num_tiles_height

class ImageTiler:
    def __init__(self, tile_size=512, overlap=100):
        self.tile_size = tile_size
        self.overlap = overlap

    def tile_image(self, image_path, output_dir):
        ImageProcessor.create_directory(output_dir)
        with Image.open(image_path) as img:
            width, height = img.size
            tile_index = 0
            for y in range(0, height, self.tile_size - self.overlap):
                for x in range(0, width, self.tile_size - self.overlap):
                    left = x
                    upper = y
                    right = min(x + self.tile_size, width)
                    lower = min(y + self.tile_size, height)
                    
                    tile = Image.new('RGB', (self.tile_size, self.tile_size), (0, 0, 0))
                    tile.paste(img.crop((left, upper, right, lower)), (0, 0))
                    tile.save(os.path.join(output_dir, f'tile_{tile_index}.png'))
                    tile_index += 1

    @staticmethod
    def process_images_in_directory(input_dir, main_output_dir, tile_size=512, overlap=100):
        all_tiles_set_dir = os.path.join(main_output_dir, 'all_tiles_set')
        ImageProcessor.create_directory(all_tiles_set_dir)
        tiler = ImageTiler(tile_size, overlap)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                image_name = os.path.splitext(filename)[0]
                image_output_dir = os.path.join(all_tiles_set_dir, image_name)
                image_path = os.path.join(input_dir, filename)
                print(f"Processing image: {filename}")
                tiler.tile_image(image_path, image_output_dir)

class YOLOInference:
    def __init__(self, model_path, confidence_threshold=0.25):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.class_names = self.model.names

    def process_image(self, image_path):
        image = cv2.imread(image_path)
        results = self.model(image)
        predictions = []
        for result in results:
            for box in result.boxes:
                conf = box.conf[0]
                if conf >= self.confidence_threshold:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    class_name = self.class_names[cls] if cls < len(self.class_names) else f"Class {cls}"
                    predictions.append({'class': class_name, 'confidence': float(conf), 'bbox': [x1, y1, x2, y2]})
        return {'image_path': image_path, 'predictions': predictions}

    def process_tile_set(self, tile_set_dir, output_txt_path):
        all_predictions = []
        for tile_name in sorted(os.listdir(tile_set_dir)):
            if tile_name.lower().endswith('.png'):
                tile_path = os.path.join(tile_set_dir, tile_name)
                result = self.process_image(tile_path)
                for pred in result['predictions']:
                    all_predictions.append({
                        'tile_name': tile_name, 'class': pred['class'],
                        'confidence': pred['confidence'], 'bbox': pred['bbox']
                    })
        with open(output_txt_path, 'w') as f:
            for pred in all_predictions:
                f.write(f"{pred['tile_name']}: {pred['class']}, Confidence {pred['confidence']:.2f}, BBox {pred['bbox']}\n")

    @staticmethod
    def process_all_tile_sets(main_input_dir, main_output_dir, model_path, confidence_threshold=0.25):
        prediction_dir = os.path.join(main_output_dir, 'prediction')
        ImageProcessor.create_directory(prediction_dir)
        yolo_inference = YOLOInference(model_path, confidence_threshold)

        for tile_set_name in os.listdir(main_input_dir):
            tile_set_path = os.path.join(main_input_dir, tile_set_name)
            if os.path.isdir(tile_set_path):
                print(f"\nProcessing tile set: {tile_set_name}")
                output_txt_path = os.path.join(prediction_dir, f'bounding_boxes_{tile_set_name}.txt')
                try:
                    yolo_inference.process_tile_set(tile_set_dir=tile_set_path, output_txt_path=output_txt_path)
                except Exception as e:
                    print(f"Error while processing {tile_set_name}: {str(e)}")

class ImageReconstructor:
    def __init__(self, bounding_boxes_path, output_dir, num_tiles_width, num_tiles_height, tile_size, overlap,
                 nmm_threshold=0.3, inclusion_threshold=0.7, coverage_threshold=0.3):
        self.bounding_boxes_path = bounding_boxes_path
        self.output_dir = output_dir
        self.num_tiles_width = num_tiles_width
        self.num_tiles_height = num_tiles_height
        self.tile_size = tile_size
        self.overlap = overlap
        self.nmm_threshold = nmm_threshold
        self.inclusion_threshold = inclusion_threshold
        self.coverage_threshold = coverage_threshold
        self.scaled_bboxes = []
        self.effective_tile_size = tile_size - overlap
        ImageProcessor.create_directory(self.output_dir)

    def parse_bounding_boxes(self):
        try:
            with open(self.bounding_boxes_path, 'r') as f:
                lines = f.readlines()
            for line in lines:
                parts = line.strip().split(': ')
                if len(parts) < 2: continue
                try:
                    bbox_info = parts[1].split(', Confidence ')
                    class_name = bbox_info[0]
                    confidence = float(bbox_info[1].split(', BBox ')[0])
                    bbox = eval(bbox_info[1].split(', BBox ')[1])
                    tile_name = parts[0]
                    tile_idx = int(tile_name.split('_')[1].split('.')[0])
                    row = tile_idx // self.num_tiles_width
                    col = tile_idx % self.num_tiles_width
                    
                    x_offset = col * self.effective_tile_size + (self.overlap if col > 0 else 0)
                    y_offset = row * self.effective_tile_size + (self.overlap if row > 0 else 0)
                    
                    x1, y1, x2, y2 = x_offset + bbox[0], y_offset + bbox[1], x_offset + bbox[2], y_offset + bbox[3]
                    
                    self.scaled_bboxes.append({
                        'class': class_name, 'confidence': confidence,
                        'bbox': [x1, y1, x2, y2], 'tile_idx': tile_idx
                    })
                except Exception as e:
                    print(f"Error parsing line: {line.strip()}. Error: {str(e)}")
        except Exception as e:
            print(f"Error reading annotation file: {str(e)}")

    def calculate_iou(self, box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1['bbox']
        x1_2, y1_2, x2_2, y2_2 = box2['bbox']
        x_left, y_top = max(x1_1, x1_2), max(y1_1, y1_2)
        x_right, y_bottom = min(x2_1, x2_2), min(y2_1, y2_2)

        if x_right < x_left or y_bottom < y_top: return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        union_area = (x2_1 - x1_1) * (y2_1 - y1_1) + (x2_2 - x1_2) * (y2_2 - y1_2) - intersection_area
        return intersection_area / union_area

    def calculate_inclusion_ratio(self, box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1['bbox']
        x1_2, y1_2, x2_2, y2_2 = box2['bbox']
        x_left, y_top = max(x1_1, x1_2), max(y1_1, y1_2)
        x_right, y_bottom = min(x2_1, x2_2), min(y2_1, y2_2)

        if x_right < x_left or y_bottom < y_top: return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        return intersection_area / box1_area if box1_area > 0 else 0.0

    def merge_covering_boxes(self, bboxes):
        merged_bboxes = []
        used_indices = set()
        for i in range(len(bboxes)):
            if i in used_indices: continue
            current_box = bboxes[i].copy()
            max_confidence = current_box['confidence']
            class_counts = defaultdict(int)
            class_counts[current_box['class']] += 1

            for j in range(len(bboxes)):
                if j == i or j in used_indices: continue
                if self.calculate_inclusion_ratio(bboxes[i], bboxes[j]) > self.coverage_threshold:
                    current_box['bbox'] = [
                        min(current_box['bbox'][0], bboxes[j]['bbox'][0]),
                        min(current_box['bbox'][1], bboxes[j]['bbox'][1]),
                        max(current_box['bbox'][2], bboxes[j]['bbox'][2]),
                        max(current_box['bbox'][3], bboxes[j]['bbox'][3])
                    ]
                    max_confidence = max(max_confidence, bboxes[j]['confidence'])
                    class_counts[bboxes[j]['class']] += 1
                    used_indices.add(j)

            current_box['class'] = max(class_counts.items(), key=lambda x: x[1])[0]
            current_box['confidence'] = max_confidence
            merged_bboxes.append(current_box)
            used_indices.add(i)
        return merged_bboxes

    def remove_fully_included_boxes(self, bboxes):
        boxes_to_keep = []
        for i, box1 in enumerate(bboxes):
            is_fully_included = any(
                i != j and self.calculate_inclusion_ratio(box1, box2) >= 1.0 
                for j, box2 in enumerate(bboxes)
            )
            if not is_fully_included:
                boxes_to_keep.append(box1)
        return boxes_to_keep

    def boxes_should_merge(self, box1, box2):
        if self.calculate_iou(box1, box2) > self.nmm_threshold: return True
        if self.calculate_inclusion_ratio(box1, box2) >= self.inclusion_threshold or \
           self.calculate_inclusion_ratio(box2, box1) >= self.inclusion_threshold: return True
        return False

    def non_max_merging(self):
        if not self.scaled_bboxes: return []
        merged_bboxes, used_indices = [], set()

        for i, box1 in enumerate(self.scaled_bboxes):
            if i in used_indices: continue
            current_box, max_confidence = box1.copy(), box1['confidence']
            class_counts = defaultdict(int)
            class_counts[box1['class']] += 1

            for j, box2 in enumerate(self.scaled_bboxes):
                if j == i or j in used_indices: continue
                if self.boxes_should_merge(box1, box2):
                    current_box['bbox'] = [
                        min(current_box['bbox'][0], box2['bbox'][0]),
                        min(current_box['bbox'][1], box2['bbox'][1]),
                        max(current_box['bbox'][2], box2['bbox'][2]),
                        max(current_box['bbox'][3], box2['bbox'][3])
                    ]
                    max_confidence = max(max_confidence, box2['confidence'])
                    class_counts[box2['class']] += 1
                    used_indices.add(j)

            current_box['class'] = max(class_counts.items(), key=lambda x: x[1])[0]
            current_box['confidence'] = max_confidence
            merged_bboxes.append(current_box)
            used_indices.add(i)

        return self.remove_fully_included_boxes(self.merge_covering_boxes(merged_bboxes))

    def save_merged_bboxes(self, merged_bboxes, output_filename):
        output_txt_path = os.path.join(self.output_dir, output_filename)
        with open(output_txt_path, 'w') as f:
            for bbox in merged_bboxes:
                x1, y1, x2, y2 = [coord - self.overlap for coord in bbox['bbox']]
                f.write(f"{bbox['class']} {bbox['confidence']:.2f} {x1} {y1} {x2} {y2}\n")
        print(f"Merged and adjusted boxes saved to {output_txt_path}")

    def process(self):
        self.parse_bounding_boxes()
        final_bboxes = self.non_max_merging()
        base_name = os.path.splitext(os.path.basename(self.bounding_boxes_path))[0]
        self.save_merged_bboxes(final_bboxes, f"final_annotations_{base_name}.txt")

def process_images(input_dir, output_dir, model_path, tile_size=512, overlap=100):
    temp_dir = os.path.join(output_dir, 'temp_processing')
    ImageProcessor.create_directory(temp_dir)

    try:
        bgr_dir = os.path.join(temp_dir, 'images_bgr')
        ImageProcessor.convert_color_space(input_dir, bgr_dir, cv2.COLOR_RGB2BGR)

        tiles_dir = os.path.join(temp_dir, 'tiles')
        ImageTiler.process_images_in_directory(bgr_dir, tiles_dir, tile_size, overlap)

        YOLOInference.process_all_tile_sets(
            main_input_dir=os.path.join(tiles_dir, 'all_tiles_set'),
            main_output_dir=tiles_dir,
            model_path=model_path,
            confidence_threshold=0.25
        )

        prediction_dir = os.path.join(tiles_dir, 'prediction')
        for filename in os.listdir(prediction_dir):
            if filename.startswith('bounding_boxes_') and filename.endswith('.txt'):
                image_name = filename.replace('bounding_boxes_', '').replace('.txt', '')
                bounding_boxes_path = os.path.join(prediction_dir, filename)

                for ext in ['.png', '.jpg', '.jpeg']:
                    original_image_path = os.path.join(bgr_dir, f"{image_name}{ext}")
                    if os.path.exists(original_image_path): break

                if os.path.exists(original_image_path):
                    width, height = ImageProcessor.get_image_dimensions(original_image_path)
                    num_tiles_width, num_tiles_height = ImageProcessor.calculate_tile_grid(width, height, tile_size, overlap)
                    image_output_dir = os.path.join(output_dir, image_name)
                    ImageProcessor.create_directory(image_output_dir)

                    ImageReconstructor(
                        bounding_boxes_path=bounding_boxes_path, output_dir=image_output_dir,
                        num_tiles_width=num_tiles_width, num_tiles_height=num_tiles_height,
                        tile_size=tile_size, overlap=overlap
                    ).process()

        print("\nProcessing completed successfully.")

    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Inference with Image Tiling and Box Merging for large images.")
    parser.add_argument("-i", "--input", required=True, help="Path to the directory containing input images.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output directory for annotations.")
    parser.add_argument("-m", "--model", required=True, help="Path to the YOLO model file (.pt).")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size (default: 512).")
    parser.add_argument("--overlap", type=int, default=100, help="Overlap between tiles (default: 100).")
    
    args = parser.parse_args()
    
    process_images(args.input, args.output, args.model, args.tile_size, args.overlap)