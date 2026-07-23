"""
utils.py

Small shared helper functions used across the pipeline.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def ensure_dir(path):
    """Create a directory (including parents) if it doesn't already exist."""
    os.makedirs(path, exist_ok=True)
    return path


def load_image(path, size=None, as_rgb=True):
    """Load an image from disk, optionally resizing and converting to RGB."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if as_rgb:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if size is not None:
        image = cv2.resize(image, size)
    return image


def save_mask(mask, path):
    """Save a boolean/float mask array as an 8-bit grayscale PNG (0 or 255)."""
    ensure_dir(os.path.dirname(path))
    binary = (mask > 0.5).astype(np.uint8) * 255 if mask.dtype != np.uint8 else mask
    cv2.imwrite(path, binary)


def plot_comparison(image1, image2, mask1, mask2, diff_map, save_path=None):
    """
    Renders a 2x3 grid: original images (top row), segmentation masks and
    the SSIM difference map (bottom row). Mirrors Figure 5.3 in the report.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(image1)
    axes[0, 0].set_title("Input Image 1")
    axes[0, 1].imshow(image2)
    axes[0, 1].set_title("Input Image 2")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(mask1, cmap="gray")
    axes[1, 0].set_title("Segmented Mask 1")
    axes[1, 1].imshow(mask2, cmap="gray")
    axes[1, 1].set_title("Segmented Mask 2")
    axes[1, 2].imshow(diff_map, cmap="hot")
    axes[1, 2].set_title("SSIM Difference Map")

    for ax_row in axes:
        for ax in ax_row:
            ax.axis("off")

    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150)
        print(f"📊 Comparison figure saved to {save_path}")
    else:
        plt.show()
    plt.close(fig)
