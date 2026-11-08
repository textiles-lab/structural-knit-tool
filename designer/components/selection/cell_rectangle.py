from dataclasses import dataclass


@dataclass(frozen=True)
class CellRectangle:
    # Right and bottom are exclusive; drag endpoints select inclusive grid cells.
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def from_cells(cls, start, end):
        return cls(min(start[0], end[0]), min(start[1], end[1]),
                   max(start[0], end[0]) + 1, max(start[1], end[1]) + 1)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def origin(self):
        return self.left, self.top

    def contains(self, cell):
        return self.left <= cell[0] < self.right and self.top <= cell[1] < self.bottom

    def contains_line(self, line):
        return self.contains(line.start) and self.contains(line.end)

    def clipped(self, width, height):
        left, top = max(0, self.left), max(0, self.top)
        right, bottom = min(width, self.right), min(height, self.bottom)
        return CellRectangle(left, top, right, bottom) if left < right and top < bottom else None
