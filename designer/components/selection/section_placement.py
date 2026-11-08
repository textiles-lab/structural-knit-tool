from dataclasses import dataclass

from .cell_rectangle import CellRectangle
from .section_data import SectionData, erase_section
from .section_rotation import SectionRotation, place_rotated_section


@dataclass
class SectionPlacement:
    section: SectionData
    origin: tuple[int, int]
    repeats: tuple[int, int] = (1, 1)
    source: CellRectangle | None = None
    stamping: bool = False
    angle: float = 0.0

    @property
    def rotation(self):
        return SectionRotation(self.origin, self.section.width * self.repeats[0],
                               self.section.height * self.repeats[1], self.angle)

    @property
    def bounds(self):
        if self.angle % 360:
            return self.rotation.bounds
        x, y = self.origin
        return CellRectangle(x, y, x + self.section.width * self.repeats[0],
                             y + self.section.height * self.repeats[1])

    def apply(self, data, width, height, default):
        if self.source is not None:
            erase_section(data, self.source, default)
        if self.angle % 360:
            place_rotated_section(data, self.section, self.repeats, self.rotation, width, height)
        else:
            self.section.place(data, self.origin, self.repeats, width, height)
