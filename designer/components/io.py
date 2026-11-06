"""PNG and knitout I/O. Outputs use raster copies supplied by the editor."""

from pathlib import Path

import numpy as np
from PIL import Image

from simulator.mesh.pattern_io import load_pattern_image

from .pattern.constants import GRAYSCALE as _GRAYSCALE


def open_pattern(path):
    return load_pattern_image(path)


def save_pattern(path, pixels):
    Image.fromarray(_GRAYSCALE[np.asarray(pixels, dtype=np.uint8)]).save(path, format="PNG")


def save_knitout(path, pixels):
    from knitout.knitout import generate_knitout

    # Finish generation before touching the destination, including existing files.
    text = generate_knitout(np.array(pixels, dtype=np.uint8, copy=True), flip_vertical=True)
    Path(path).write_text(text, encoding="utf-8")
