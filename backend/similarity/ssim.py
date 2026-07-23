"""
backend/similarity/ssim.py

Structural-similarity-based change detection between two segmentation
masks, as described in Section 3.5 / 4.5 of the project report. Also
computes IoU and an approximate construction-progress percentage based on
the change in road pixel count between the two masks.
"""

import numpy as np
from skimage.metrics import structural_similarity as ssim


def compute_ssim(mask1, mask2):
    """
    Returns (score, diff_map) where score is the global SSIM similarity
    (1.0 = identical) and diff_map is a per-pixel similarity map suitable
    for visualization with a 'hot' colormap.
    """
    score, diff_map = ssim(mask1, mask2, full=True)
    return score, diff_map


def compute_iou(mask1, mask2):
    """Intersection-over-Union between two binary masks."""
    m1 = mask1 > 127
    m2 = mask2 > 127
    intersection = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def compute_progress_percent(mask1, mask2):
    """
    Estimates construction progress as the percentage change in road-pixel
    count between the earlier (mask1) and later (mask2) segmentation masks.
    Mirrors the "Change Detection Table" in Appendix C of the report.
    """
    pixels1 = int(np.sum(mask1 > 127))
    pixels2 = int(np.sum(mask2 > 127))

    if pixels1 == 0:
        return 0.0 if pixels2 == 0 else 100.0

    change = ((pixels2 - pixels1) / pixels1) * 100
    return float(change)


def compare_segmented_images(mask1, mask2):
    """
    Runs the full comparison pipeline between two segmentation masks and
    returns a summary dict:
        {
            "ssim": float,
            "iou": float,
            "progress_percent": float,
            "diff_map": np.ndarray,
        }
    """
    mask1 = np.asarray(mask1)
    mask2 = np.asarray(mask2)

    if mask1.shape != mask2.shape:
        raise ValueError(
            f"Mask shapes must match for comparison, got {mask1.shape} vs {mask2.shape}"
        )

    ssim_score, diff_map = compute_ssim(mask1, mask2)
    iou_score = compute_iou(mask1, mask2)
    progress_percent = compute_progress_percent(mask1, mask2)

    return {
        "ssim": ssim_score,
        "iou": iou_score,
        "progress_percent": progress_percent,
        "diff_map": diff_map,
    }
