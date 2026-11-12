# Button metadata uses the same IDs as the editing state.

from .tool_type import ToolType

TOOLS = [
    ("Brush", ToolType.BRUSH, "\U0001F58C"),
    ("Line", ToolType.LINE, "\U0001FBB0"),
    ("Bucket", ToolType.BUCKET, "\U0001FAA3"),
    ("Guide", ToolType.GUIDE, "\U0001F4CF"),
    ("Select", ToolType.SELECT, "\U0001F532"),
]
