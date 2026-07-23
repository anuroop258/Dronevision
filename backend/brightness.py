"""
backend/brightness.py

Analyzes each input image's brightness and contrast, then recommends which
segmentation path (`resnet_model.py` or `unet_model.py`) main.py should
route it through. Well-lit, high-contrast images go straight through the
standard ResNet path; darker or flatter images are routed to the U-Net path,
which applies CLAHE contrast enhancement before prediction.
"""

import cv2
import numpy as np

from config import BRIGHTNESS_LOW_THRESHOLD, CONTRAST_LOW_THRESHOLD


def _analyze_single_image(image_path):
    """Computes mean brightness and contrast (std-dev) for one image."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return {"error": f"Could not read image: {image_path}"}

    brightness = float(np.mean(image))
    contrast = float(np.std(image))

    if brightness < BRIGHTNESS_LOW_THRESHOLD or contrast < CONTRAST_LOW_THRESHOLD:
        suggestion = "Use U-Net preprocessing"
    else:
        suggestion = "Use ResNet preprocessing"

    return {
        "brightness": brightness,
        "contrast": contrast,
        "suggestion": suggestion,
    }


def check_brightness_contrast(image_paths):
    """
    Runs brightness/contrast analysis on a list of image paths.

    Returns a dict mapping each image path to its analysis result:
        {
            "<path>": {"brightness": ..., "contrast": ..., "suggestion": "..."},
            ...
        }
    Entries for unreadable images contain an "error" key instead.
    """
    results = {}
    for path in image_paths:
        results[path] = _analyze_single_image(path)
    return results
