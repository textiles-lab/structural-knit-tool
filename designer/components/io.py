# JSON output
#
# NOTE: A small portion of this code (io.py) was written prior to our lab's statement on AI,
# and thus it retains artefacts partially written by an LLM (Codex), we manually
# verified and read through the code for correctness.
#
#
# Please see our lab statement here: https://textiles.cs.cmu.edu/ai/
import json
from pathlib import Path

import numpy as np
from PIL import Image

from simulator.mesh.pattern_io import quantize_pattern_values, shape_mask_from_image

from ..constants import MAX_DIMENSION
from .designer_state import DesignerStateTracker
from .layer.constants import LAYERS
from .layer.layer_data import LayerData
from .line.line_geometry import LineGeometry
from .pattern.constants import GRAYSCALE as _GRAYSCALE


def open_pattern(path):
    return open_layer_png(path, "pattern")


def open_layer_png(path, layer):
    if layer not in LAYERS:
        raise ValueError(f"Unknown layer: {layer}")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("Please select a PNG image.")
        if max(image.size) > MAX_DIMENSION:
            raise ValueError(f"Image dimensions must be at most {MAX_DIMENSION}.")
        if layer == "pattern":
            pixels = quantize_pattern_values(np.asarray(image.convert("L")))
        elif layer == "shape":
            pixels = shape_mask_from_image(image)
        else:
            pixels = np.asarray(image.convert("RGBA"))
        return pixels.copy()


def save_pattern(path, pixels):
    save_layer_png(path, "pattern", pixels)


def save_layer_png(path, layer, pixels):
    if layer not in LAYERS:
        raise ValueError(f"Unknown layer: {layer}")
    pixels = np.asarray(pixels)
    if layer == "pattern":
        pixels = _GRAYSCALE[pixels]
    elif layer == "shape":
        pixels = np.where(pixels, 0, 255).astype(np.uint8)
    Image.fromarray(pixels).save(path, format="PNG")


def _line_from_data(data, layer):
    value = tuple(data["value"]) if layer == "colors" else data["value"]
    return LineGeometry(
        start=tuple(data["start"]), end=tuple(data["end"]), value=value,
        width=data["width"], height=data["height"],
    )


def _line_to_data(line, layer):
    #  scalars and enum values into JSON format
    if layer == "colors":
        value = [int(channel) for channel in line.value]
    elif layer == "shape":
        value = bool(line.value)
    else:
        value = int(line.value)
    return {
        "start": [int(item) for item in line.start],
        "end": [int(item) for item in line.end], "value": value,
        "width": int(line.width), "height": int(line.height),
    }


def save_design(path, state: DesignerStateTracker) -> None:
    # save active pixels and  geometry
    height, width = state.height, state.width
    layers = {}
    for name in LAYERS:
        layer = state.layer(name)
        layers[name] = {
            "buffer": layer.active_buffer(height, width).tolist(),
            "lines": [_line_to_data(line, name) for line in layer.lines],
            "guides": [_line_to_data(guide, name) for guide in layer.guides],
        }
    # Finish
    text = json.dumps({"version": 1, "height": height, "width": width, "layers": layers})
    Path(path).write_text(text + "\n", encoding="utf-8")


def load_design(path) -> DesignerStateTracker:
    # read design safe
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if type(document["version"]) is not int or document["version"] != 1:
            raise ValueError("Unsupported design version; expected version 1.")
        height, width = document["height"], document["width"]
        if any(type(size) is not int or not 1 <= size <= MAX_DIMENSION for size in (height, width)):
            raise ValueError(f"Design dimensions must be integers between 1 and {MAX_DIMENSION}.")
        layers = {}
        for name in LAYERS:
            data = document["layers"][name]
            pixels = np.asarray(data["buffer"])
            expected = (height, width, 4) if name == "colors" else (height, width)
            if pixels.shape != expected:
                raise ValueError(f"{name} buffer does not match the design dimensions.")
            if name == "shape":
                if pixels.dtype.kind != "b":
                    raise ValueError("Shape pixels must be booleans.")
            else:
                maximum = 2 if name == "pattern" else 255
                if pixels.dtype.kind not in "iu" or np.any(pixels < 0) or np.any(pixels > maximum):
                    raise ValueError(f"{name} pixels must be integers between 0 and {maximum}.")
                pixels = pixels.astype(np.uint8)
            layers[name] = LayerData(
                pixels,
                [_line_from_data(line, name) for line in data["lines"]],
                [_line_from_data(guide, name) for guide in data["guides"]],
            )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid design structure: {error}") from error
    state = DesignerStateTracker(height=height, width=width)
    for name, layer in layers.items():
        target = state.layer(name)
        target.buffer, target.lines, target.guides = layer.buffer, layer.lines, layer.guides
    return state


def save_knitout(path, pixels, *, shape_mask=None, carrier_count=1, skip_bind_off=False):
    from knitout.knitout import generate_knitout

    shape = None if shape_mask is None else np.array(shape_mask, dtype=bool, copy=True)
    # An unchanged Shape layer keeps the original full-grid knitting behavior.
    if shape is not None and shape.all():
        shape = None
    # Finish generation before touching the destination, including existing files.
    text = generate_knitout(
        np.array(pixels, dtype=np.uint8, copy=True), flip_vertical=True,
        shape_mask=shape, testing_mode=carrier_count == 2,
        skip_bind_off=skip_bind_off,
    )
    Path(path).write_text(text, encoding="utf-8")
