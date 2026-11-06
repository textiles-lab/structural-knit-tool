# Editable grid geometry and its stitch behavior, independent of the canvas view.

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..utils import stroke_spans
from ..pattern.pattern_value import PatternValue
from .constants import LINE_STITCH_VALUES


@dataclass
class LineGeometry:
    # Keep geometry in grid space; future transforms shouldn't depend on zoom/pan.
    start: tuple[int, int]
    end: tuple[int, int]
    value: int | bool | tuple[int, int, int, int] = PatternValue.KNIT
    width: int = 1
    height: int = 1

    def __post_init__(self):
        for point in (self.start, self.end):
            if len(point) != 2 or any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                for value in point
            ):
                raise ValueError("Line endpoints must be integer (x, y) cell coordinates.")

    def contains_cell(self, cell: tuple[int, int]) -> bool:
        # Check the swept footprint, not just the thin line between endpoints.
        start = (self.start[0] - cell[0], self.start[1] - cell[1])
        end = (self.end[0] - cell[0], self.end[1] - cell[1])
        return next(stroke_spans(
            start, end, 1, 1, stroke_width=self.width, stroke_height=self.height,
        ), None) is not None

    def rasterize(self, buffer, *, convert_folds=False):
        """Apply this line's footprint to a supplied raster, clipping at its edges."""
        # Compositing passes a temporary array here. The tracker decides whether
        # to keep that result, so displaying/exporting never consumes the geometry.
        value = self.to_stitch() if convert_folds and self.value in LINE_STITCH_VALUES else self.value
        height, width = buffer.shape[:2]
        for row, first, last in stroke_spans(
            self.start, self.end, width, height,
            stroke_width=self.width, stroke_height=self.height,
        ):
            buffer[row, first:last] = value

    def to_stitch(self) -> int:
        # Convert a pattern line's fold value into an actual stitch for raster output.
        x1, y1 = self.start
        x2, y2 = self.end
        # Keep the existing epsilon: changing it also changes some diagonal cases.
        slope = np.abs((y2 - y1 + 1e-6) / (x2 - x1 + 1e-6))
        if self.value == PatternValue.MOUNTAIN:
            # Steeper mountain folds use Knit; flatter ones use Purl.
            return PatternValue.KNIT if slope > 1 else PatternValue.PURL
        if self.value == PatternValue.VALLEY:
            return PatternValue.PURL if slope > 1 else PatternValue.KNIT
        return self.value
