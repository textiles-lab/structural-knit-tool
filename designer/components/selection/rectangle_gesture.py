from dataclasses import dataclass

from .cell_rectangle import CellRectangle


@dataclass
class RectangleGesture:
    mode: str
    anchor: tuple[int, int]
    current: tuple[int, int]
    origin: tuple[int, int] = (0, 0)
    additive: bool = False

    @property
    def rectangle(self):
        return CellRectangle.from_cells(self.anchor, self.current)

    @property
    def moved_origin(self):
        return (self.origin[0] + self.current[0] - self.anchor[0],
                self.origin[1] + self.current[1] - self.anchor[1])
