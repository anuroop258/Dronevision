"""
backend/segmentation/resnet_model.py

Inference wrapper used when `brightness.py` recommends "ResNet preprocessing"
for a given image (typically higher-contrast, well-lit images where the
ResNet-heavy feature path performs best). Loads the shared ResNet-U-Net
model and runs prediction, writing the resulting binary mask to disk.
"""

import os
import cv2
import numpy as np

from backend.segmentation.model import build_resnet_unet
from config import MODEL_WEIGHTS_PATH, IMAGE_SIZE

_model = None


def _get_model():
    """Lazily build/load the model so importing this module is cheap."""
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


def preprocess_image(image_path):
    """Load an image, resize to the model's expected input, normalize to [0,1]."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32) / 255.0
    return image


def predict_with_resnet(image_path, output_path):
    """
    Runs the ResNet-U-Net model on a single image and saves the predicted
    binary road mask (0/255 grayscale PNG) to `output_path`.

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
        print(f"❌ ResNet prediction failed for {image_path}: {e}")
        return None
