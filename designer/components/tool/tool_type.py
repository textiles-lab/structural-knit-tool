# Tool IDs shared by editing state, the canvas, and its buttons.

from enum import IntEnum


class ToolType(IntEnum):
    BRUSH = 0
    LINE = 1
    BUCKET = 2
    GUIDE = 3
    SELECT = 4
