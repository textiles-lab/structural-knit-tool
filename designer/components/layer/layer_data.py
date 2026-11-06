# Single layer design data, separate from whichever tool is selected.

from dataclasses import dataclass, field

from numpy.typing import NDArray

from ..line.line_geometry import LineGeometry


@dataclass
class LayerData:
    buffer: NDArray
    # Each layer gets its own lists. Sharing a default list would mix layers up.
    lines: list[LineGeometry] = field(default_factory=list)
    guides: list[LineGeometry] = field(default_factory=list)

    def active_buffer(self, height, width):
        """A writable view of the active region, even when stored data is larger."""
        return self.buffer[:height, :width]

    def composite(self, height, width, *, lines=None, convert_folds=False):
        """Copy the requested region and apply lines without changing stored data."""
        pixels = self.active_buffer(height, width).copy()
        # Later lines win at overlaps. A supplied list can include drag previews;
        # the layer's committed list and its buffer stay as they were.
        for line in self.lines if lines is None else lines:
            line.rasterize(pixels, convert_folds=convert_folds)
        return pixels
