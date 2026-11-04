# Design data tracker for updating the canvas, as well as geometry
# and pattern buffer helpers.

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .pattern import LINE_STITCHES, MAX_DIMENSION, validate_grid

LINE_STITCH_VALUES = frozenset(value for _, value, _ in LINE_STITCHES)

# --------------- VECTOR LOGIC ----------------
@dataclass
class LineGeometry:
    start: tuple[int, int]
    end: tuple[int, int]
    value: int | bool | tuple[int, int, int, int] = 0
    width: int = 1
    height: int = 1

    def __post_init__(self):
        _validate_dimensions(self.height, self.width)
        for point in (self.start, self.end):
            if len(point) != 2 or any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                for value in point
            ):
                raise ValueError("Line endpoints must be integer (x, y) cell coordinates.")

    def contains_cell(self, cell: tuple[int, int]) -> bool:
        """Whether the swept footprint covers a grid cell, including its end caps."""
        start = (self.start[0] - cell[0], self.start[1] - cell[1])
        end = (self.end[0] - cell[0], self.end[1] - cell[1])
        return next(stroke_spans(
            start, end, 1, 1, stroke_width=self.width, stroke_height=self.height,
        ), None) is not None


def line_to_stitch(line: LineGeometry) -> int:
    """Assign a fold line to Knit (0), Interlock (1), or Purl (2).

    Placeholder for conversion using the line's endpoints, footprint, and
    mountain/valley value. For now, every fold line maps to grey Interlock.
    """
    return 1


@dataclass
class LayerData:
    # for shape/color/pattern, each has a differentdata layer.
    buffer: NDArray
    lines: list[LineGeometry] = field(default_factory=list)
    guides: list[LineGeometry] = field(default_factory=list)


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
    # Keep the original Bresenham phase while clipping. Restarting the stroke at
    # a clipped endpoint shifts some pixels when resizing or flattening a line.
    x, y = start
    dx, dy = abs(end[0] - x), abs(end[1] - y)
    sx, sy = (1 if end[0] >= x else -1), (1 if end[1] >= y else -1)
    if dx == dy == 0:
        if 0 <= x < width and 0 <= y < height:
            yield x, y
        return
    horizontal = dx >= dy
    major, minor = (dx, dy) if horizontal else (dy, dx)
    origin, direction, limit = (x, sx, width) if horizontal else (y, sy, height)
    first = max(0, -origin if direction > 0 else origin - limit + 1)
    last = min(major, limit - 1 - origin if direction > 0 else origin)
    for step in range(first, last + 1):
        offset = (2 * step * minor + major) // (2 * major)
        col = x + sx * (step if horizontal else offset)
        row = y + sy * (offset if horizontal else step)
        if 0 <= col < width and 0 <= row < height:
            yield col, row


def stroke_spans(start, end, width, height, *, stroke_width=1, stroke_height=1):
    _validate_dimensions(stroke_height, stroke_width)
    left, top = (stroke_width - 1) // 2, (stroke_height - 1) // 2
    right, bottom = stroke_width // 2, stroke_height // 2
    shifted_start = (start[0] + right, start[1] + bottom)
    shifted_end = (end[0] + right, end[1] + bottom)
    first = np.full(height, width, dtype=np.intp)
    last = np.zeros(height, dtype=np.intp)
    for col, row in clipped_cells(
        shifted_start, shifted_end, width + stroke_width - 1, height + stroke_height - 1,
    ):
        col, row = col - right, row - bottom
        x0, x1 = max(0, col - left), min(width, col + right + 1)
        y0, y1 = max(0, row - top), min(height, row + bottom + 1)
        # A Bresenham path is monotonic, so its rectangles cover one contiguous
        # span per row. Merge them before painting to avoid repeated cell writes.
        np.minimum(first[y0:y1], x0, out=first[y0:y1])
        np.maximum(last[y0:y1], x1, out=last[y0:y1])
    for row in np.flatnonzero(first < last):
        yield int(row), int(first[row]), int(last[row])


# --------------- DESIGN STATE TRACKER ----------------
class DesignerStateTracker:
    def __init__(self, height: int, width: int):
        _validate_dimensions(height, width)

        self._pattern, self._shape, self._colors = (
            LayerData(buffer) for buffer in self._new_buffers(height, width)
        )
        
        #height,width duh
        self._height = int(height)
        self._width = int(width)
        self._stitch_width = 1
        self._stitch_height = 1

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
    def stitch_width(self) -> int:
        return self._stitch_width

    @property
    def stitch_height(self) -> int:
        return self._stitch_height

    def set_stitch_size(self, width: int, height: int) -> None:
        """Set the shared footprint for future Stitch and Line strokes."""
        _validate_dimensions(height, width)
        self._stitch_width, self._stitch_height = int(width), int(height)

    @property
    def pattern(self) -> LayerData:
        return self._pattern

    @property
    def shape(self) -> LayerData:
        return self._shape

    @property
    def colors(self) -> LayerData:
        return self._colors

    @property
    def active_pattern(self) -> NDArray[np.uint8]:
        return self._pattern.buffer[:self.height, :self.width]

    @property
    def active_shape(self) -> NDArray[np.bool_]:
        return self._shape.buffer[:self.height, :self.width]

    @property
    def active_colors(self) -> NDArray[np.uint8]:
        return self._colors.buffer[:self.height, :self.width]

    # Smart resizing of buffers, I thought this was helpful because
    # I kept accidentally fucking up and losing data.
    def resize(self, *, height: int, width: int) -> None:
        _validate_dimensions(height, width)
        stored_height, stored_width = self._pattern.buffer.shape
        if height > stored_height or width > stored_width:
            pattern, shape, colors = self._new_buffers(
                max(height, stored_height), max(width, stored_width),
            )
            pattern[:stored_height, :stored_width] = self._pattern.buffer
            shape[:stored_height, :stored_width] = self._shape.buffer
            colors[:stored_height, :stored_width] = self._colors.buffer
            self._pattern.buffer, self._shape.buffer, self._colors.buffer = pattern, shape, colors
        self._height, self._width = int(height), int(width)

    # This way you will indeed lose data.
    def crop_to_size(self) -> None:
        pattern = self.active_pattern.copy(order="C")
        shape = self.active_shape.copy(order="C")
        colors = self.active_colors.copy(order="C")
        self._pattern.buffer, self._shape.buffer, self._colors.buffer = pattern, shape, colors

    def set_pattern(self, pixels: ArrayLike) -> None:
        # ~Start fresh~ from validated stitches, resetting other layers.
        pattern = validate_grid(pixels)
        height, width = pattern.shape
        _, shape, colors = self._new_buffers(height, width)
        self._pattern, self._shape, self._colors = (
            LayerData(buffer) for buffer in (pattern, shape, colors)
        )
        self._height, self._width = height, width

    @staticmethod
    def _rasterize_pattern_lines(buffer, lines):
        height, width = buffer.shape
        for line in lines:
            stitch = line_to_stitch(line) if line.value in LINE_STITCH_VALUES else line.value
            for row, first, last in stroke_spans(
                line.start, line.end, width, height,
                stroke_width=line.width, stroke_height=line.height,
            ):
                buffer[row, first:last] = stitch

    def composite_pattern(self, *, lines=None) -> NDArray[np.uint8]:
        """Render active stitches and lines into a copy, leaving editable state intact."""
        pixels = self.active_pattern.copy()
        self._rasterize_pattern_lines(pixels, self.pattern.lines if lines is None else lines)
        return pixels

    def flatten_pattern_lines(self) -> bool:
        """Burn lines into stored cells (including hidden cells), then discard their geometry."""
        if not self.pattern.lines:
            return False
        pixels = self.pattern.buffer.copy()
        self._rasterize_pattern_lines(pixels, self.pattern.lines)
        self.pattern.buffer[:] = pixels
        self.pattern.lines.clear()
        return True

    def paint_segment(
        self, start: tuple[int, int], end: tuple[int, int], stitch: int,
    ) -> bool:
        # Paint the shared footprint; return whether any active cell changed.
        changed = False
        for row, first, last in stroke_spans(
            start, end, self.width, self.height,
            stroke_width=self.stitch_width, stroke_height=self.stitch_height,
        ):
            cells = self._pattern.buffer[row, first:last]
            if np.any(cells != stitch):
                cells[:] = stitch
                changed = True
        return changed
