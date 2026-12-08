"""Shared image preprocessing for training, evaluation and the demo."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = (32, 32)


def preprocess(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Accept a path, PIL image, or uint8 RGB array. Return float32 RGB in [0, 1]."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return preprocess(opened)

    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a uint8 RGB array of shape (height, width, 3).")
        image = Image.fromarray(image)

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / np.float32(255)