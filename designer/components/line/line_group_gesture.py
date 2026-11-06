# Moving one or more lines uses one grid offset and a separate set of previews.

from copy import deepcopy
from dataclasses import dataclass, field, replace

from .line_geometry import LineGeometry


@dataclass
class LineGroupGesture:
    anchor: tuple[int, int]
    originals: dict[int, LineGeometry]
    # A Ctrl-click toggles on release. A Ctrl-drag should move the group instead.
    toggle_on_click: int | None = None
    previews: dict[int, LineGeometry] = field(init=False)
    moved: bool = field(default=False, init=False)

    def __post_init__(self):
        self.originals = deepcopy(self.originals)
        self.previews = deepcopy(self.originals)

    def update(self, cell):
        dx, dy = cell[0] - self.anchor[0], cell[1] - self.anchor[1]
        self.moved = self.moved or dx != 0 or dy != 0
        # Always start from the originals. Moving back and forth shouldn't add drift.
        self.previews = {
            index: replace(
                line,
                start=(line.start[0] + dx, line.start[1] + dy),
                end=(line.end[0] + dx, line.end[1] + dy),
            )
            for index, line in self.originals.items()
        }
