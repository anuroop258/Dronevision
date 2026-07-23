"""
config.py

Central configuration for paths and hyperparameters, so nothing is
hardcoded inside the pipeline scripts.
"""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
MASKS_DIR = os.path.join(DATASET_DIR, "masks")

MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_WEIGHTS_PATH = os.path.join(MODELS_DIR, "resnet_unet.h5")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# --- Image / model settings ---
IMAGE_SIZE = (256, 256)     # (width, height) — matches the 256x256 input used in the report
NUM_CLASSES = 1              # binary: road vs. non-road

# --- Training hyperparameters (mirrors Section 4.4 of the report) ---
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# --- Brightness/contrast routing thresholds ---
BRIGHTNESS_LOW_THRESHOLD = 90     # mean pixel intensity below this -> favor U-Net/CLAHE path
CONTRAST_LOW_THRESHOLD = 40       # std-dev below this -> favor U-Net/CLAHE path
