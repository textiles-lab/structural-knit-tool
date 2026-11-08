from copy import deepcopy
from dataclasses import dataclass

from .section_data import SectionData


@dataclass
class SectionClipboard:
    layer: str | None = None
    section: SectionData | None = None
    origin: tuple[int, int] = (0, 0)

    def copy(self, layer, section, origin):
        self.layer, self.section, self.origin = layer, deepcopy(section), origin
