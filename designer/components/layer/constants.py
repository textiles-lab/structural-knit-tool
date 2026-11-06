# Storage keys and matching tab/status labels, in the same order.

from ..pattern.pattern_value import PatternValue

LAYERS = ("pattern", "shape", "colors")
LAYER_LABELS = ("Pattern", "Shaping", "Color")

# Color buffers use zero in every RGBA channel for a fully transparent layer.
LAYER_DEFAULT_VALUES = {"pattern": PatternValue.INTERLOCK, "shape": True, "colors": 0}
