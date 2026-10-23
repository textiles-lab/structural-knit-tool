from pathlib import Path

import numpy as np
from PIL import Image


def quantize_pattern_values(values):
    values = np.asarray(values, dtype=np.uint8)
    if values.ndim != 2:
        raise ValueError("Pattern image data must be a 2D grayscale array.")
    return np.where(values < 15, 0, np.where(values < 220, 1, 2)).astype(np.uint8)


def load_pattern_image(path):
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Pattern not found: {image_path}")
    values = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    return quantize_pattern_values(values)


def shape_mask_from_image(image):
    image = image.convert("RGBA")
    rgba = np.asarray(image, dtype=np.uint8)
    alpha = rgba[:, :, 3]
    if np.any(alpha < 255):
        return alpha > 0

    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return gray < 250


def load_shape_mask(path):
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Shape mask not found: {image_path}")
    return shape_mask_from_image(Image.open(image_path))


def read_colorwork_rgb(file_path):
    return np.asarray(Image.open(file_path).convert("RGB"), dtype=np.uint8)
