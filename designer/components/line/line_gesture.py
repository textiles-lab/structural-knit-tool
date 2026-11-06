# Temporary drawing and endpoint edits. Whole-line moves use LineGroupGesture.
from dataclasses import dataclass, replace

from .line_geometry import LineGeometry


@dataclass
class LineGesture:
    mode: str
    anchor: tuple[int, int]
    preview: LineGeometry
    index: int | None = None
    original: LineGeometry | None = None

    def __post_init__(self):
        if self.mode not in ("draw", "start", "end"):
            raise ValueError(f"Unknown line gesture: {self.mode}")
        if self.mode != "draw" and self.original is None:
            raise ValueError("Editing an existing line needs its original geometry.")
        # Keep copies so dragging never leaks into the line we're editing.
        self.preview = replace(self.preview)
        if self.original is not None:
            self.original = replace(self.original)

    def update(self, cell: tuple[int, int]) -> None:
        # Move the preview in grid space, preserving the initial grab offset.
        if self.mode == "draw":
            self.preview = replace(self.preview, end=cell)
            return
        dx, dy = cell[0] - self.anchor[0], cell[1] - self.anchor[1]
        endpoint = getattr(self.original, self.mode)
        moved = (endpoint[0] + dx, endpoint[1] + dy)
        self.preview = replace(self.original, **{self.mode: moved})
