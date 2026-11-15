# Button metadata uses the same IDs as the editing state.

from pathlib import Path

from .tool_type import ToolType

_ICONS_DIR = Path(__file__).resolve().parent / "icons"

TOOLS = [
    ("Brush", ToolType.BRUSH, _ICONS_DIR / "brush.png"),
    ("Line", ToolType.LINE, _ICONS_DIR / "pen.png"),
    ("Bucket", ToolType.BUCKET, _ICONS_DIR / "bucket.png"),
    ("Guide", ToolType.GUIDE, _ICONS_DIR / "guide.png"),
    ("Select", ToolType.SELECT, _ICONS_DIR / "select.png"),
]
