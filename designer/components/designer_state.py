from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .layer.constants import LAYERS, LAYER_DEFAULT_VALUES
from .layer.layer_data import LayerData
from .layer.raster import flood_fill, new_layer_buffer, paint_segment
from .line.constants import LINE_STITCH_VALUES
from .pattern.pattern_value import PatternValue
from .selection.section_data import SectionData, erase_section, translated_line


class DesignerStateTracker:
    def __init__(self, height: int, width: int):
        self._pattern, self._shape, self._colors = (
            LayerData(new_layer_buffer(layer, height, width)) for layer in LAYERS
        )

        # Active dimensions can be smaller than the buffers we're keeping around.
        self._height = int(height)
        self._width = int(width)
        self._stitch_width = 1
        self._stitch_height = 1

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
        # Set the shared footprint for future Stitch and Line strokes.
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

    def layer(self, name: str) -> LayerData:
        if name not in LAYERS:
            raise ValueError(f"Unknown layer: {name}")
        return getattr(self, name)

    @property
    def active_pattern(self) -> NDArray[np.uint8]:
        # These active slices are writable views, including when storage is larger.
        return self._pattern.active_buffer(self.height, self.width)

    @property
    def active_shape(self) -> NDArray[np.bool_]:
        return self._shape.active_buffer(self.height, self.width)

    @property
    def active_colors(self) -> NDArray[np.uint8]:
        return self._colors.active_buffer(self.height, self.width)

    # Smart resizing of buffers, I thought this was helpful because
    # I kept accidentally fucking up and losing data.
    def resize(self, *, height: int, width: int) -> None:
        stored_height, stored_width = self._pattern.buffer.shape
        if height > stored_height or width > stored_width:
            pattern, shape, colors = (
                new_layer_buffer(layer, max(height, stored_height), max(width, stored_width))
                for layer in LAYERS
            )
            pattern[:stored_height, :stored_width] = self._pattern.buffer
            shape[:stored_height, :stored_width] = self._shape.buffer
            colors[:stored_height, :stored_width] = self._colors.buffer
            self._pattern.buffer, self._shape.buffer, self._colors.buffer = (
                pattern,
                shape,
                colors,
            )
        self._height, self._width = int(height), int(width)

    # This way you will indeed lose data.
    def crop_to_size(self) -> None:
        pattern = self.active_pattern.copy(order="C")
        shape = self.active_shape.copy(order="C")
        colors = self.active_colors.copy(order="C")
        self._pattern.buffer, self._shape.buffer, self._colors.buffer = (
            pattern,
            shape,
            colors,
        )

    def crop_to_rectangle(self, rectangle) -> None:
        for name in LAYERS:
            data = self.layer(name)
            data.buffer = data.buffer[
                rectangle.top:rectangle.bottom, rectangle.left:rectangle.right,
            ].copy(order="C")
            # Keep editable geometry, including lines crossing the new canvas edges.
            data.lines[:] = [translated_line(line, -rectangle.left, -rectangle.top) for line in data.lines]
            data.guides[:] = [translated_line(guide, -rectangle.left, -rectangle.top) for guide in data.guides]
        self._height, self._width = rectangle.height, rectangle.width

    def set_pattern(self, pixels: ArrayLike) -> None:
        pattern = np.array(pixels, dtype=np.uint8, copy=True)
        height, width = pattern.shape
        self._pattern, self._shape, self._colors = (
            LayerData(pattern),
            LayerData(new_layer_buffer("shape", height, width)),
            LayerData(new_layer_buffer("colors", height, width)),
        )
        self._height, self._width = height, width

    def clear_layer(self, layer) -> None:
        # Reset one layer's pixels and geometry to a fresh layer's defaults.
        data = self.layer(layer)
        # Clear stored cells too, so growing the grid won't bring old data back.
        # Fill in place to keep existing writable views and layer references working.
        data.buffer.fill(LAYER_DEFAULT_VALUES[layer])
        data.lines.clear()
        data.guides.clear()

    def set_layer_pixels(self, name: str, pixels: ArrayLike) -> None:
        # Replace one layer, growing each active axis to fit without resampling.
        # Copy first, including when pixels is a view of this state.
        pixels = np.array(pixels, dtype=self.layer(name).buffer.dtype, copy=True)
        height, width = pixels.shape[:2]
        self.resize(height=max(self.height, height), width=max(self.width, width))
        self.clear_layer(name)
        self.layer(name).buffer[:height, :width] = pixels

    def capture_section(self, layer, rectangle):
        return SectionData.capture(self.layer(layer), rectangle)

    def erase_section(self, layer, rectangle):
        erase_section(self.layer(layer), rectangle, LAYER_DEFAULT_VALUES[layer])

    def place_section(self, layer, placement):
        placement.apply(self.layer(layer), self.width, self.height, LAYER_DEFAULT_VALUES[layer])

    def add_line(self, layer, line, *, guides=False) -> int:
        data = self.layer(layer)
        lines = data.guides if guides else data.lines
        lines.append(line)
        return len(lines) - 1

    def update_line(
        self, layer, index, *, guides=False, start=None, end=None, value=None, width=None, height=None
    ) -> bool:
        data = self.layer(layer)
        changes = {
            name: item
            for name, item in (
                ("start", start),
                ("end", end),
                ("value", value),
                ("width", width),
                ("height", height),
            )
            if item is not None
        }
        line = (data.guides if guides else data.lines)[index]
        candidate = replace(line, **changes)
        if candidate == line:
            return False
        # The canvas records one history snapshot around each committed action.
        # Keep references stable while selection still uses today's list indices.
        for name in ("start", "end", "value", "width", "height"):
            setattr(line, name, getattr(candidate, name))
        return True

    def remove_lines(self, layer, indices, *, guides=False) -> bool:
        data = self.layer(layer)
        lines = data.guides if guides else data.lines
        indices = sorted(set(indices), reverse=True)
        if not indices:
            return False
        # Work backwards so removing one line doesn't shift the next one's index.
        # The canvas clears its selection after this; other layer lists don't move.
        for index in indices:
            del lines[index]
        return True

    def send_lines_to_back(self, layer, indices):
        lines = self.layer(layer).lines
        selected = set(indices)
        # Keep the selected lines' relative stacking order behind all other lines.
        order = [index for index in range(len(lines)) if index in selected]
        order.extend(index for index in range(len(lines)) if index not in selected)
        lines[:] = [lines[index] for index in order]
        positions = {old: new for new, old in enumerate(order)}
        # Preserve click order so the same line continues to drive the controls.
        return [positions[index] for index in indices]

    def composite_layer(self, layer: str, *, lines=None) -> NDArray:
        # Display/export gets a temporary raster. The editable buffer and lines stay put.
        return self.layer(layer).composite(
            self.height, self.width, lines=lines, convert_folds=layer == "pattern",
        )

    def composite_pattern(self, *, lines=None) -> NDArray[np.uint8]:
        return self.composite_layer("pattern", lines=lines)

    def composite_shape(self, *, lines=None) -> NDArray[np.bool_]:
        return self.composite_layer("shape", lines=lines)

    def composite_colors(self, *, lines=None) -> NDArray[np.uint8]:
        return self.composite_layer("colors", lines=lines)

    def flatten_pattern_lines(self) -> bool:
        return self.flatten_layer("pattern")

    def flatten_layer(self, layer: str) -> bool:
        data = self.layer(layer)
        if not data.lines:
            return False
        # Include hidden cells, and rasterize a copy before touching the real buffer.
        pixels = data.composite(*data.buffer.shape[:2], convert_folds=layer == "pattern")
        data.buffer[:] = pixels
        data.lines.clear()
        return True

    # Might wanna rename this eventually:
    def paint_segment(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        stitch: int,
    ) -> bool:
        if stitch not in (PatternValue.KNIT, PatternValue.INTERLOCK, PatternValue.PURL):
            raise ValueError(
                "Pixel stitches must be 0 (Knit), 1 (Interlock), or 2 (Purl)."
            )
        return self.paint_layer_segment("pattern", start, end, stitch)

    def paint_layer_segment(self, layer, start, end, value) -> bool:
        data = self.layer(layer)
        return paint_segment(
            data.active_buffer(self.height, self.width), start, end, value,
            stroke_width=self.stitch_width, stroke_height=self.stitch_height,
        )

    def flood_fill_layer(self, layer, cell: tuple[int, int], value) -> bool:
        # Fill an edge-connected composite region into the active raster, preserving vectors.
        data = self.layer(layer)
        # if layer == "pattern" and value in LINE_STITCH_VALUES:
        #    raise ValueError("Fold values are available only for editable lines.")
        col, row = cell
        if not (0 <= col < self.width and 0 <= row < self.height):
            return False

        return flood_fill(
            data.active_buffer(self.height, self.width),
            self.composite_layer(layer), cell, value,
        )
