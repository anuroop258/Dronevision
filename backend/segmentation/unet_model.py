"""
backend/segmentation/unet_model.py

Inference wrapper used when `brightness.py` recommends the U-Net-favoring
path — typically for lower-contrast or unevenly lit images, where relying
more heavily on the decoder's spatial detail helps recover boundaries that
the ResNet feature path alone might blur.

Shares the same underlying ResNet34+U-Net model and weights as
`resnet_model.py`; the two entry points exist to keep `main.py`'s routing
logic explicit and to allow each path to apply different pre/post-processing
in the future (e.g. contrast-limited histogram equalization for U-Net's
path) without touching the other.
"""

import os
import cv2
import numpy as np

from backend.segmentation.model import build_resnet_unet
from config import MODEL_WEIGHTS_PATH, IMAGE_SIZE

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = build_resnet_unet(input_shape=(*IMAGE_SIZE, 3))
        if os.path.exists(MODEL_WEIGHTS_PATH):
            _model.load_weights(MODEL_WEIGHTS_PATH)
        else:
            print(f"⚠️  No trained weights found at {MODEL_WEIGHTS_PATH}. "
                  f"Using randomly initialized weights — run train.py first "
                  f"for meaningful predictions.")
    return _model


def _apply_clahe(image):
    """
    Contrast Limited Adaptive Histogram Equalization — improves local
    contrast on the low-light / low-contrast images this path is chosen for.
    """
    lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    lab = cv2.merge((l_channel, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return enhanced.astype(np.float32) / 255.0


def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32) / 255.0
    image = _apply_clahe(image)
    return image


def predict_with_unet(image_path, output_path):
    """
    Runs the ResNet-U-Net model (with CLAHE-enhanced preprocessing) on a
    single image and saves the predicted binary road mask to `output_path`.

    Returns the output path on success, or None on failure.
    """
    try:
        model = _get_model()
        image = preprocess_image(image_path)
        batch = np.expand_dims(image, axis=0)

        pred = model.predict(batch, verbose=0)[0, :, :, 0]
        mask = (pred > 0.5).astype(np.uint8) * 255

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, mask)
        return output_path
    except Exception as e:
        print(f"❌ U-Net prediction failed for {image_path}: {e}")
        return None
