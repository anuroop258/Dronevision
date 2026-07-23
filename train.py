"""
train.py

Trains the ResNet34-U-Net segmentation model on the annotated road dataset.
Mirrors the training procedure in Section 4.4 of the project report:
Binary Cross-Entropy loss, Adam optimizer, batch size 8, 50 epochs,
learning rate 0.001, 256x256 input images. Tracks accuracy and IoU.
"""

import argparse

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from backend.segmentation.model import build_resnet_unet
from dataset import load_dataset, augmented_generator
from config import (
    MODEL_WEIGHTS_PATH, MODELS_DIR, IMAGE_SIZE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE,
)
from utils import ensure_dir


def iou_metric(y_true, y_pred, threshold=0.5):
    """Intersection-over-Union metric, computed on-the-fly during training."""
    y_pred_bin = tf.cast(y_pred > threshold, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred_bin)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred_bin) - intersection
    return intersection / (union + tf.keras.backend.epsilon())


def build_and_compile_model():
    model = build_resnet_unet(input_shape=(*IMAGE_SIZE, 3))
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", iou_metric],
    )
    return model


def train(epochs=EPOCHS, batch_size=BATCH_SIZE):
    ensure_dir(MODELS_DIR)

    print("📦 Loading dataset...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset()
    print(f"   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    model = build_and_compile_model()
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_WEIGHTS_PATH, monitor="val_iou_metric",
                         mode="max", save_best_only=True, save_weights_only=True,
                         verbose=1),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]

    train_gen = augmented_generator(X_train, y_train, batch_size)
    steps_per_epoch = max(1, len(X_train) // batch_size)

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val),
        epochs=epochs,
        callbacks=callbacks,
    )

    print("\n📊 Evaluating on held-out test set...")
    test_results = model.evaluate(X_test, y_test, verbose=1)
    for name, value in zip(model.metrics_names, test_results):
        print(f"   {name}: {value:.4f}")

    print(f"\n✅ Best model weights saved to {MODEL_WEIGHTS_PATH}")
    return history


def parse_args():
    parser = argparse.ArgumentParser(description="Train the DroneVision segmentation model")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                         help="(informational — edit config.py to actually change LR)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size)
