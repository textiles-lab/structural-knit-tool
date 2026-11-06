# Fold values and line editing settings. Keep Qt objects in the canvas.

from ..pattern.pattern_value import PatternValue

LINE_STITCHES = (
    ("Mountain", PatternValue.MOUNTAIN, "#ff0000"),
    ("Valley", PatternValue.VALLEY, "#0000ff"),
)
LINE_STITCH_VALUES = frozenset(value for _, value, _ in LINE_STITCHES)

# Screen pixels, so zoom and stitch ratio don't change how easy lines are to grab.
LINE_HIT_TOLERANCE = 6
LINE_HANDLE_RADIUS = 4
LINE_OVERLAY_WIDTH = 1
LINE_SELECTED_OVERLAY_WIDTH = 3
LINE_OVERLAY_HALO_WIDTH = 2  # Extra width around the colored overlay.

# Keep the raster visible as context while editing lines.
LINE_MODE_RASTER_ALPHA = 166  # 65% opacity
LINE_PASTE_OFFSET = 2  # Stitch cells right/down for each successive paste.
