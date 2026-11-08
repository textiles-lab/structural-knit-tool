import math

import numpy as np

from .cell_rectangle import CellRectangle
from .section_data import translated_line


class SectionRotation:
    def __init__(self, origin, width, height, angle):
        self.width, self.height = width, height
        self.center = (origin[0] + width / 2, origin[1] + height / 2)
        self.cos = round(math.cos(math.radians(angle)), 12)
        self.sin = round(math.sin(math.radians(angle)), 12)

    def to_canvas(self, x, y):
        x, y = x - self.width / 2, y - self.height / 2
        return (self.center[0] + self.cos * x - self.sin * y,
                self.center[1] + self.sin * x + self.cos * y)

    def to_local(self, x, y):
        x, y = x - self.center[0], y - self.center[1]
        return (self.width / 2 + self.cos * x + self.sin * y,
                self.height / 2 - self.sin * x + self.cos * y)

    @property
    def corners(self):
        return tuple(self.to_canvas(x, y) for x, y in (
            (0, 0), (self.width, 0), (self.width, self.height), (0, self.height),
        ))

    @property
    def bounds(self):
        xs, ys = zip(*self.corners)
        return CellRectangle(math.floor(min(xs)), math.floor(min(ys)),
                             math.ceil(max(xs)), math.ceil(max(ys)))


def place_rotated_section(data, section, repeats, rotation, width, height):
    visible = rotation.bounds.clipped(width, height)
    if visible is None:
        return
    rows, cols = np.mgrid[visible.top:visible.bottom, visible.left:visible.right]
    x, y = rotation.to_local(cols + 0.5, rows + 0.5)
    covered = (x >= 0) & (x < rotation.width) & (y >= 0) & (y < rotation.height)
    source_x = np.floor(x[covered]).astype(np.intp) % section.width
    source_y = np.floor(y[covered]).astype(np.intp) % section.height
    target = data.buffer[visible.top:visible.bottom, visible.left:visible.right]
    target[covered] = section.pixels[source_y, source_x]

    canvas = CellRectangle(0, 0, width, height)

    def tile_at(cell):
        x, y = rotation.to_local(cell[0] + 0.5, cell[1] + 0.5)
        if 0 <= x < rotation.width and 0 <= y < rotation.height:
            return math.floor(x / section.width), math.floor(y / section.height)
        return None

    def replaced(line):
        # Crossing lines stay put, including crossings between adjacent tiles.
        if not canvas.contains_line(line):
            return False
        start = tile_at(line.start)
        return start is not None and start == tile_at(line.end)

    data.lines[:] = [line for line in data.lines if not replaced(line)]
    if not section.lines:
        return

    # restrict geometry copies to tiles overlapping the inverse viewport bounds.
    local = [rotation.to_local(x, y) for x, y in ((0, 0), (width, 0), (width, height), (0, height))]
    xs, ys = zip(*local)
    first_col = max(0, math.floor(min(xs) / section.width))
    last_col = min(repeats[0], math.ceil(max(xs) / section.width))
    first_row = max(0, math.floor(min(ys) / section.height))
    last_row = min(repeats[1], math.ceil(max(ys) / section.height))
    for row in range(first_row, last_row):
        for col in range(first_col, last_col):
            for line in section.lines:
                copied = translated_line(line, col * section.width, row * section.height)
                # Transform cell centers, then snap endpoints to the nearest cells.
                copied.start = tuple(math.floor(v) for v in rotation.to_canvas(
                    copied.start[0] + 0.5, copied.start[1] + 0.5,
                ))
                copied.end = tuple(math.floor(v) for v in rotation.to_canvas(
                    copied.end[0] + 0.5, copied.end[1] + 0.5,
                ))
                if canvas.contains_line(copied):
                    data.lines.append(copied)
