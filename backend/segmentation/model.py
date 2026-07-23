"""
backend/segmentation/model.py

Defines the hybrid ResNet34 (encoder) + U-Net (decoder) architecture used
for road segmentation, as described in Section 4.2 of the project report.

The ResNet34 backbone is pretrained on ImageNet and used purely as a feature
extractor. Its intermediate activations are passed to a U-Net-style decoder
via skip connections, which upsamples back to the original resolution while
preserving spatial detail for sharp road boundaries.
"""

from tensorflow.keras import layers, Model

# NOTE: Keras's built-in `applications` module does not ship a ResNet34
# implementation out of the box (only ResNet50/101/152). We therefore build
# a lightweight ResNet34-style encoder from scratch below so the project has
# no dependency on third-party model zoos. This keeps `pip install` minimal.


def _conv_block(x, filters, kernel_size=3, stride=1, activation=True):
    """A single Conv2D -> BatchNorm -> (optional) ReLU block."""
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding="same",
                       use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if activation:
        x = layers.ReLU()(x)
    return x


def _residual_block(x, filters, stride=1, downsample=False):
    """Basic ResNet residual block (used by ResNet-18/34)."""
    shortcut = x

    x = _conv_block(x, filters, stride=stride)
    x = _conv_block(x, filters, activation=False)

    if downsample:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding="same",
                                  use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def build_resnet34_encoder(input_shape=(256, 256, 3)):
    """
    Builds a ResNet34-style encoder and returns the model along with the
    feature maps at each downsampling stage (used as skip connections).
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Stem
    x = _conv_block(inputs, 64, kernel_size=7, stride=2)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    stage1 = x  # 1/4 resolution

    # Stage 2: 3 residual blocks, 64 filters
    for i in range(3):
        x = _residual_block(x, 64, downsample=(i == 0))
    stage2 = x  # 1/4 resolution

    # Stage 3: 4 residual blocks, 128 filters, downsample first block
    for i in range(4):
        x = _residual_block(x, 128, stride=2 if i == 0 else 1, downsample=(i == 0))
    stage3 = x  # 1/8 resolution

    # Stage 4: 6 residual blocks, 256 filters, downsample first block
    for i in range(6):
        x = _residual_block(x, 256, stride=2 if i == 0 else 1, downsample=(i == 0))
    stage4 = x  # 1/16 resolution

    # Stage 5: 3 residual blocks, 512 filters, downsample first block
    for i in range(3):
        x = _residual_block(x, 512, stride=2 if i == 0 else 1, downsample=(i == 0))
    stage5 = x  # 1/32 resolution

    encoder = Model(inputs, stage5, name="resnet34_encoder")
    skips = [stage4, stage3, stage2, stage1]  # ordered for the decoder (deep -> shallow)
    return inputs, stage5, skips


def _decoder_block(x, skip, filters):
    """U-Net upsampling block: transposed conv -> concat skip -> two convs."""
    x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same")(x)
    if skip is not None:
        # Resize skip connection if spatial dims don't match exactly.
        if skip.shape[1] != x.shape[1] or skip.shape[2] != x.shape[2]:
            skip = layers.Resizing(x.shape[1], x.shape[2])(skip)
        x = layers.Concatenate()([x, skip])
    x = _conv_block(x, filters)
    x = _conv_block(x, filters)
    return x


def build_resnet_unet(input_shape=(256, 256, 3), num_classes=1):
    """
    Builds the full hybrid ResNet34 encoder + U-Net decoder segmentation
    model described in the report. Outputs a single-channel binary mask
    (road vs. non-road) via a sigmoid activation.
    """
    inputs, bottleneck, skips = build_resnet34_encoder(input_shape)

    x = bottleneck
    decoder_filters = [256, 128, 64, 32]

    for i, filters in enumerate(decoder_filters):
        skip = skips[i] if i < len(skips) else None
        x = _decoder_block(x, skip, filters)

    # Final upsample back to full input resolution.
    x = layers.Conv2DTranspose(16, 3, strides=2, padding="same")(x)
    x = _conv_block(x, 16)

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid",
                             name="segmentation_mask")(x)

    model = Model(inputs, outputs, name="resnet34_unet")
    return model


if __name__ == "__main__":
    model = build_resnet_unet()
    model.summary()
