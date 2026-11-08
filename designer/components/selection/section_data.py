from copy import deepcopy
from dataclasses import dataclass, replace

from numpy.typing import NDArray

from ..line.line_geometry import LineGeometry
from .cell_rectangle import CellRectangle


def translated_line(line, dx, dy):
    return replace(deepcopy(line), start=(line.start[0] + dx, line.start[1] + dy),
                   end=(line.end[0] + dx, line.end[1] + dy))


def erase_section(data, rectangle, default):
    data.buffer[rectangle.top:rectangle.bottom, rectangle.left:rectangle.right] = default
    data.lines[:] = [line for line in data.lines if not rectangle.contains_line(line)]


@dataclass
class SectionData:
    pixels: NDArray
    lines: list[LineGeometry]

    @classmethod
    def capture(cls, data, rectangle):
        return cls(
            data.buffer[rectangle.top:rectangle.bottom, rectangle.left:rectangle.right].copy(),
            [translated_line(line, -rectangle.left, -rectangle.top)
             for line in data.lines if rectangle.contains_line(line)],
        )

    @property
    def width(self):
        return self.pixels.shape[1]

    @property
    def height(self):
        return self.pixels.shape[0]

    def tiles(self, origin, repeats, width, height):
        # skip tiles outside the active canvas, even for large repeat counts.
        x, y = origin
        for row in range(max(0, -y // self.height), min(repeats[1], (height - y + self.height - 1) // self.height)):
            for col in range(max(0, -x // self.width), min(repeats[0], (width - x + self.width - 1) // self.width)):
                left, top = x + col * self.width, y + row * self.height
                yield CellRectangle(left, top, left + self.width, top + self.height)

    def place(self, data, origin, repeats, width, height):
        # remove destination geometry before adding any copies, preserving tile order ect ect 
        for tile in self.tiles(origin, repeats, width, height):
            visible = tile.clipped(width, height)
            data.lines[:] = [line for line in data.lines if not visible.contains_line(line)]
        canvas = CellRectangle(0, 0, width, height)
        for tile in self.tiles(origin, repeats, width, height):
            visible = tile.clipped(width, height)
            source_x, source_y = visible.left - tile.left, visible.top - tile.top
            data.buffer[visible.top:visible.bottom, visible.left:visible.right] = self.pixels[
                source_y:source_y + visible.height, source_x:source_x + visible.width,
            ]
            for line in self.lines:
                copied = translated_line(line, tile.left, tile.top)
                if canvas.contains_line(copied):
                    data.lines.append(copied)
