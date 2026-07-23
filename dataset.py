"""
dataset.py

Dataset loading, splitting, and augmentation for training the ResNet-U-Net
segmentation model. Expects paired images/masks in:

    dataset/images/*.jpg (or .png)
    dataset/masks/*.png   (same filename stem as the corresponding image)

Augmentation (rotation, flip, brightness shift) mirrors Section 4.3 of the
project report.
"""

import os
import glob

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from config import IMAGES_DIR, MASKS_DIR, IMAGE_SIZE, TRAIN_SPLIT, VAL_SPLIT


def _find_pairs():
    """Matches each image file to a mask file with the same filename stem."""
    image_files = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.*")))
    pairs = []
    for img_path in image_files:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        mask_candidates = glob.glob(os.path.join(MASKS_DIR, f"{stem}.*"))
        if mask_candidates:
            pairs.append((img_path, mask_candidates[0]))
    return pairs


def load_dataset():
    """
    Loads all image/mask pairs, resizes them, and splits into
    train/val/test sets according to the ratios in config.py.

    Returns: (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    pairs = _find_pairs()
    if not pairs:
        raise FileNotFoundError(
            f"No image/mask pairs found. Place aerial images in {IMAGES_DIR} "
            f"and matching ground-truth masks (same filename stem) in {MASKS_DIR}."
        )

    images, masks = [], []
    for img_path, mask_path in pairs:
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMAGE_SIZE).astype(np.float32) / 255.0

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, IMAGE_SIZE)
        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=-1)

        images.append(img)
        masks.append(mask)

    X = np.array(images)
    y = np.array(masks)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=TRAIN_SPLIT, random_state=42
    )
    val_ratio = VAL_SPLIT / (1 - TRAIN_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=val_ratio, random_state=42
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def augment(image, mask):
    """
    Applies random rotation, horizontal flip, and brightness shift to an
    image/mask pair (mask is transformed identically for spatial augments,
    left untouched for brightness).
    """
    # Random horizontal flip
    if np.random.rand() > 0.5:
        image = np.fliplr(image)
        mask = np.fliplr(mask)

    # Random rotation (90-degree increments, keeps things simple & fast)
    if np.random.rand() > 0.5:
        k = np.random.choice([1, 2, 3])
        image = np.rot90(image, k)
        mask = np.rot90(mask, k)

    # Random brightness shift
    if np.random.rand() > 0.5:
        factor = np.random.uniform(0.8, 1.2)
        image = np.clip(image * factor, 0.0, 1.0)

    return image, mask


def augmented_generator(X, y, batch_size):
    """Simple infinite generator yielding augmented batches for model.fit()."""
    n = len(X)
    while True:
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            batch_X, batch_y = [], []
            for i in batch_idx:
                img, msk = augment(X[i], y[i])
                batch_X.append(img)
                batch_y.append(msk)
            yield np.array(batch_X), np.array(batch_y)
