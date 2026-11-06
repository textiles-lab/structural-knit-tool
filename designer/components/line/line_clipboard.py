# An in-app clipboard for editable lines. Pixels and other clipboard contents stay separate.

from copy import deepcopy
from dataclasses import dataclass, field, replace

from .constants import LINE_PASTE_OFFSET
from .line_geometry import LineGeometry


@dataclass
class LineClipboard:
    layer: str | None = None
    lines: list[LineGeometry] = field(default_factory=list)
    paste_count: int = 0

    def copy(self, layer, lines):
        self.layer = layer
        # Copies survive edits/deletion of their source, including mutable color values.
        self.lines = deepcopy(lines)
        self.paste_count = 0

    def paste(self, layer):
        # Layer values mean different things (stitches, booleans, RGBA).
        # Keep copies in their source layer instead of guessing how to convert them.
        if layer != self.layer or not self.lines:
            return []
        self.paste_count += 1
        offset = LINE_PASTE_OFFSET * self.paste_count
        # Offset each paste so you can grab the new group without hitting its source.
        return [
            replace(
                line,
                start=(line.start[0] + offset, line.start[1] + offset),
                end=(line.end[0] + offset, line.end[1] + offset),
            )
            for line in deepcopy(self.lines)
        ]
