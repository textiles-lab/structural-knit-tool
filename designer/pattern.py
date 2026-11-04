from pathlib import Path

import numpy as np
from PIL import Image

from simulator.mesh.pattern_io import load_pattern_image


STITCHES = (("Knit", 0, "#000000"), ("Interlock", 1, "#888888"), ("Purl", 2, "#eeeeee"))
LINE_STITCHES = (("Mountain", 3, "#ff0000"), ("Valley", 4, "#0000ff"))
GRAYSCALE = np.array([0, 136, 238], dtype=np.uint8)
MAX_DIMENSION = 1000


def validate_grid(pixels):
    pixels = np.asarray(pixels)
    if pixels.ndim != 2 or not all(1 <= size <= MAX_DIMENSION for size in pixels.shape):
        raise ValueError(f"Pattern must be a 2D grid with 1–{MAX_DIMENSION} rows and columns.")
    if not np.isin(pixels, (0, 1, 2)).all():
        raise ValueError("Stitch values must be 0 (Knit), 1 (Interlock), or 2 (Purl).")
    return pixels.astype(np.uint8, copy=True)


def open_pattern(path):
    return validate_grid(load_pattern_image(path))


def save_pattern(path, pixels):
    Image.fromarray(GRAYSCALE[validate_grid(pixels)]).save(path, format="PNG")


def save_knitout(path, pixels):
    from knitout.knitout import generate_knitout

    # Finish generation before touching the destination, including existing files.
    text = generate_knitout(validate_grid(pixels), flip_vertical=True)
    Path(path).write_text(text, encoding="utf-8")
