# Raster stitch metadata. Fold metadata belongs to editable lines.

import numpy as np

from .pattern_value import PatternValue

STITCHES = (
    ("Knit", PatternValue.KNIT, "#000000"),
    ("Interlock", PatternValue.INTERLOCK, "#888888"),
    ("Purl", PatternValue.PURL, "#eeeeee"),
)
GRAYSCALE = np.array([0, 136, 238], dtype=np.uint8)
