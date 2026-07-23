"""
main.py

End-to-end pipeline: given two drone images captured at different times,
this script:
  1. Analyzes brightness/contrast to pick the right preprocessing route.
  2. Segments the road region in each image (ResNet or U-Net path).
  3. Compares the two segmentation masks with SSIM/IoU to quantify progress.
  4. Saves masks, a visual comparison figure, and prints a summary.

Usage:
    python main.py --image1 dataset/images/week1.jpg --image2 dataset/images/week3.jpg
"""

import os
import argparse

import cv2
import numpy as np

from backend.brightness import check_brightness_contrast
from backend.segmentation.resnet_model import predict_with_resnet
from backend.segmentation.unet_model import predict_with_unet
from backend.similarity.ssim import compare_segmented_images

from config import OUTPUT_DIR
from utils import ensure_dir, load_image, plot_comparison


def run_pipeline(image_path_1, image_path_2, output_folder=OUTPUT_DIR):
    image_paths = [image_path_1, image_path_2]
    ensure_dir(output_folder)

    # --- Step 1: Brightness & Contrast Analysis ---
    print("🔎 Checking brightness & contrast...")
    suggestions = check_brightness_contrast(image_paths)

    # --- Step 2: Predict with the appropriate model based on suggestions ---
    segmented_outputs = []

    for path in image_paths:
        result = suggestions.get(path)

        if not result or "error" in result:
            print(f"⚠️  Skipping {path} due to error.")
            continue

        suggestion = result["suggestion"]
        filename = os.path.basename(path)

        if suggestion == "Use ResNet preprocessing":
            print(f"➡️  Routing to ResNet model: {path}")
            output_path = os.path.join(output_folder, f"resnet_output_{filename}")
            pred_path = predict_with_resnet(path, output_path)
        else:
            print(f"➡️  Routing to U-Net model: {path}")
            output_path = os.path.join(output_folder, f"unet_output_{filename}")
            pred_path = predict_with_unet(path, output_path)

        # Load the segmentation mask into a NumPy array
        if isinstance(pred_path, str) and os.path.exists(pred_path):
            mask_array = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            segmented_outputs.append(np.squeeze(mask_array))
        else:
            print(f"⚠️  Failed to get valid output for {path}")

    # --- Step 3: Compare Segmented Outputs ---
    if len(segmented_outputs) == 2:
        print("\n🔬 Comparing segmentations using SSIM, IoU, and Progress...")
        results = compare_segmented_images(segmented_outputs[0], segmented_outputs[1])

        print("\n📋 Summary:")
        print(f"   - SSIM Score      : {results['ssim']:.4f}")
        print(f"   - IoU Score       : {results['iou']:.4f}")
        print(f"   - Progress Change : {results['progress_percent']:+.2f}%")

        # Save a visual comparison figure
        try:
            img1 = load_image(image_path_1)
            img2 = load_image(image_path_2)
            comparison_path = os.path.join(output_folder, "comparison.png")
            plot_comparison(img1, img2, segmented_outputs[0], segmented_outputs[1],
                             results["diff_map"], save_path=comparison_path)
        except Exception as e:
            print(f"⚠️  Could not generate comparison figure: {e}")

        return results
    else:
        print("⚠️  Not enough outputs to compare.")
        return None


def parse_args():
    parser = argparse.ArgumentParser(description="Drone-Based Construction Monitoring pipeline")
    parser.add_argument("--image1", required=True, help="Path to the earlier-stage drone image")
    parser.add_argument("--image2", required=True, help="Path to the later-stage drone image")
    parser.add_argument("--output", default=OUTPUT_DIR, help="Directory to save outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.image1, args.image2, args.output)
    print("\n✅ Pipeline completed.")
