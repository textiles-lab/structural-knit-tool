from dataclasses import dataclass

from .cell_rectangle import CellRectangle
from .section_data import SectionData, erase_section


@dataclass
class SectionPlacement:
    section: SectionData
    origin: tuple[int, int]
    repeats: tuple[int, int] = (1, 1)
    source: CellRectangle | None = None
    stamping: bool = False

    @property
    def bounds(self):
        x, y = self.origin
        return CellRectangle(x, y, x + self.section.width * self.repeats[0],
                             y + self.section.height * self.repeats[1])

    def apply(self, data, width, height, default):
        if self.source is not None:
            erase_section(data, self.source, default)
        self.section.place(data, self.origin, self.repeats, width, height)
