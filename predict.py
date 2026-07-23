"""
predict.py

Standalone inference on a single drone image. Uses the same
brightness/contrast routing logic as main.py to pick between the ResNet
and U-Net prediction paths, then saves the resulting binary road mask.

Usage:
    python predict.py --image dataset/images/week1.jpg --output outputs/week1_mask.png
"""

import argparse

from backend.brightness import check_brightness_contrast
from backend.segmentation.resnet_model import predict_with_resnet
from backend.segmentation.unet_model import predict_with_unet


def predict_single(image_path, output_path):
    suggestion = check_brightness_contrast([image_path])[image_path]

    if "error" in suggestion:
        print(f"❌ {suggestion['error']}")
        return None

    if suggestion["suggestion"] == "Use ResNet preprocessing":
        print(f"➡️  Routing to ResNet model (brightness={suggestion['brightness']:.1f}, "
              f"contrast={suggestion['contrast']:.1f})")
        result = predict_with_resnet(image_path, output_path)
    else:
        print(f"➡️  Routing to U-Net model (brightness={suggestion['brightness']:.1f}, "
              f"contrast={suggestion['contrast']:.1f})")
        result = predict_with_unet(image_path, output_path)

    if result:
        print(f"✅ Mask saved to {result}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Run road segmentation on a single image")
    parser.add_argument("--image", required=True, help="Path to the input drone image")
    parser.add_argument("--output", required=True, help="Path to save the output mask")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_single(args.image, args.output)
