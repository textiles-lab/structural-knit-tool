# Design data tracker for updating the canvas, as well as geometry
# and pattern buffer helpers.

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .pattern import MAX_DIMENSION, validate_grid

# --------------- VECTOR LOGIC ----------------
@dataclass
class LineGeometry:
    start: tuple[float, float]
    end: tuple[float, float]


# To avoid crashing:
def _validate_dimensions(height: int, width: int) -> None:
    if any(
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, Integral)
        or not 1 <= size <= MAX_DIMENSION
        for size in (height, width)
    ):
        raise ValueError(f"Grid dimensions must be integers between 1 and {MAX_DIMENSION}.")


def line_cells(start: tuple[int, int], end: tuple[int, int]):
    # Bresenham cells connecting two integer grid coordinates.
    # basically point snapping:
    x, y = start
    x1, y1 = end
    dx, dy = abs(x1 - x), -abs(y1 - y)
    sx, sy = (1 if x < x1 else -1), (1 if y < y1 else -1)
    error = dx + dy
    while True:
        yield x, y
        if x == x1 and y == y1:
            return
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


def clipped_cells(start, end, width, height):
    # Clip a stroke before rasterizing
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    enter, leave = 0.0, 1.0
    for direction, distance in (
        (-dx, x + 0.5), (dx, width - 0.5 - x),
        (-dy, y + 0.5), (dy, height - 0.5 - y),
    ):
        if direction == 0:
            if distance < 0:
                return
        elif direction < 0:
            enter = max(enter, distance / direction)
        else:
            leave = min(leave, distance / direction)
        if enter > leave:
            return

    def cell_at_fraction(fraction):
        return (
            max(0, min(width - 1, math.floor(x + fraction * dx + 0.5))),
            max(0, min(height - 1, math.floor(y + fraction * dy + 0.5))),
        )

    yield from line_cells(cell_at_fraction(enter), cell_at_fraction(leave))


# --------------- DESIGN STATE TRACKER ----------------
class DesignerStateTracker:
    def __init__(self, height: int, width: int):
        _validate_dimensions(height, width)

        # This is the pattern, shape and color data, currently NDArrays, but
        # might consider a more space-efficient representation?
        self._pattern, self._shape, self._colors = self._new_buffers(height, width)
        
        #height,width duh
        self._height = int(height)
        self._width = int(width)

        # TODO: ADD vector tooling.. it will be done.
        self.lines: list[LineGeometry] = []
        self.guides: list[LineGeometry] = []

    @staticmethod
    def _new_buffers(height: int, width: int):
        return (
            np.full((height, width), 1, dtype=np.uint8),
            np.ones((height, width), dtype=np.bool_),
            np.zeros((height, width, 4), dtype=np.uint8),
        )

    # Properties: accessible like ... canvas.height ect
    @property
    def height(self) -> int:
        return self._height

    @property
    def width(self) -> int:
        return self._width

    @property
    def pattern(self) -> NDArray[np.uint8]:
        return self._pattern

    @property
    def shape(self) -> NDArray[np.bool_]:
        return self._shape

    @property
    def colors(self) -> NDArray[np.uint8]: # uint8 RGBA.
        return self._colors

    @property
    def active_pattern(self) -> NDArray[np.uint8]:
        return self._pattern[:self.height, :self.width]

    @property
    def active_shape(self) -> NDArray[np.bool_]:
        return self._shape[:self.height, :self.width]

    @property
    def active_colors(self) -> NDArray[np.uint8]:
        return self._colors[:self.height, :self.width]

    # Smart resizing of buffers, I thought this was helpful because
    # I kept accidentally fucking up and losing data.
    def resize(self, *, height: int, width: int) -> None:
        _validate_dimensions(height, width)
        stored_height, stored_width = self._pattern.shape
        if height > stored_height or width > stored_width:
            pattern, shape, colors = self._new_buffers(
                max(height, stored_height), max(width, stored_width),
            )
            pattern[:stored_height, :stored_width] = self._pattern
            shape[:stored_height, :stored_width] = self._shape
            colors[:stored_height, :stored_width] = self._colors
            self._pattern, self._shape, self._colors = pattern, shape, colors
        self._height, self._width = int(height), int(width)

    # This way you will indeed lose data.
    def crop_to_size(self) -> None:
        pattern = self.active_pattern.copy(order="C")
        shape = self.active_shape.copy(order="C")
        colors = self.active_colors.copy(order="C")
        self._pattern, self._shape, self._colors = pattern, shape, colors

    def set_pattern(self, pixels: ArrayLike) -> None:
        # ~Start fresh~ from validated stitches, resetting other layers.
        pattern = validate_grid(pixels)
        height, width = pattern.shape
        _, shape, colors = self._new_buffers(height, width)
        self._pattern, self._shape, self._colors = pattern, shape, colors
        self._height, self._width = height, width
        self.lines = []
        self.guides = []

    def paint_segment(
        self, start: tuple[int, int], end: tuple[int, int], stitch: int,
    ) -> bool:
        # Paint a clipped pixel stroke; return whether any active cell changed.
        if (
            isinstance(stitch, (bool, np.bool_))
            or not isinstance(stitch, Integral)
            or stitch not in (0, 1, 2)
        ):
            raise ValueError("Stitch must be 0 (Knit), 1 (Interlock), or 2 (Purl).")
        changed = False
        for col, row in clipped_cells(start, end, self.width, self.height):
            if self._pattern[row, col] != stitch:
                self._pattern[row, col] = stitch
                changed = True
        return changed