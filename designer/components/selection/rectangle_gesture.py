from dataclasses import dataclass
import math

from .cell_rectangle import CellRectangle


@dataclass
class RectangleGesture:
    mode: str
    anchor: tuple[int, int]
    current: tuple[int, int]
    origin: tuple[int, int] = (0, 0)
    additive: bool = False
    center: tuple[float, float] = (0.0, 0.0)
    angle: float = 0.0
    pointer_angle: float = 0.0

    @property
    def rectangle(self):
        return CellRectangle.from_cells(self.anchor, self.current)

    @property
    def moved_origin(self):
        return (self.origin[0] + self.current[0] - self.anchor[0],
                self.origin[1] + self.current[1] - self.anchor[1])

    def rotated_angle(self, point, snap=False):
        pointer = math.degrees(math.atan2(point[1] - self.center[1], point[0] - self.center[0]))
        angle = self.angle + pointer - self.pointer_angle
        return (round(angle / 15) * 15 if snap else angle) % 360
