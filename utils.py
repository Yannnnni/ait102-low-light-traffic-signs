"""Shared image preprocessing for training, evaluation and the demo."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = (32, 32)


def preprocess(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Turn a path, Pillow image, or uint8 RGB array into model input.

    Resize the whole image to 32 by 32 and return float32 RGB in [0, 1].
    """
    if isinstance(image, (str, Path)):
        # Use the same preprocessing steps for files and in-memory images.
        with Image.open(image) as opened:
            return preprocess(opened)

    if isinstance(image, np.ndarray):
        # Arrays should contain raw RGB pixels before normalization.
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a uint8 RGB array of shape (height, width, 3).")
        image = Image.fromarray(image)

    # Apply the camera's orientation tag before resizing the image.
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    # Scale 8-bit pixel values from [0, 255] to [0, 1].
    return np.asarray(resized, dtype=np.float32) / np.float32(255)
