# Per-layer tool settings / Editor state.

from dataclasses import dataclass, field

from ..line.line_selection import LineSelection
from ..tool.tool_type import ToolType
from ..selection.cell_rectangle import CellRectangle


@dataclass
class LayerEditState:
    value: int | bool | tuple[int, int, int, int]
    tool: int = ToolType.BRUSH
    width: int = 1
    height: int = 1
    # Each layer remembers its own group; switching layers doesn't mix selections.
    selection: LineSelection = field(default_factory=LineSelection)
    guide_selection: LineSelection = field(default_factory=LineSelection)
    guides_visible: bool = True
    rectangle: CellRectangle | None = None
