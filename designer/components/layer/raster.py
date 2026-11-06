# Array operations for layer pixels. The tracker calls these when committing edits.
# They don't know about tools, selections, signals, or the viewport.

import numpy as np

from ..utils import stroke_spans
from .constants import LAYER_DEFAULT_VALUES


def new_layer_buffer(layer, height, width):
    # Allocate this layer's pixel format with the same defaults
    shape = (height, width, 4) if layer == "colors" else (height, width)
    dtype = np.bool_ if layer == "shape" else np.uint8
    return np.full(shape, LAYER_DEFAULT_VALUES[layer], dtype=dtype)


def paint_segment(buffer, start, end, value, *, stroke_width=1, stroke_height=1):
    # Paint a clipped rectangular footprint into the supplied writable view.
    height, width = buffer.shape[:2]
    changed = False
    for row, first, last in stroke_spans(
        start, end, width, height,
        stroke_width=stroke_width, stroke_height=stroke_height,
    ):
        cells = buffer[row, first:last]
        if np.any(cells != value):
            cells[:] = value
            changed = True
    return changed


def flood_fill(buffer, pixels, cell, value):
    #fill tool yippe
    height, width = buffer.shape[:2]
    col, row = cell
    target = pixels[row, col]
    if np.array_equal(target, value):
        return False
    matching = pixels == target
    if pixels.ndim == 3:
        matching = matching.all(axis=2)

    # technically fills based on both line and pixel data (prior to collapsing)
    pending = [(row, col)]
    changed = False
    while pending:
        row, col = pending.pop()
        if not matching[row, col]:
            continue
        first, last = col, col + 1
        while first > 0 and matching[row, first - 1]:
            first -= 1
        while last < width and matching[row, last]:
            last += 1
        matching[row, first:last] = False
        cells = buffer[row, first:last]
        if np.any(cells != value):
            cells[:] = value
            changed = True
        for adjacent in (row - 1, row + 1):
            if 0 <= adjacent < height:
                candidates = matching[adjacent, first:last]
                starts = candidates & np.concatenate(([True], ~candidates[:-1]))
                pending.extend(
                    (adjacent, first + int(offset))
                    for offset in np.flatnonzero(starts)
                )
    return changed
