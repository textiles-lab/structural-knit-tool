from .designer_state import DesignerStateTracker, LineGeometry

# Data class information so we can ACCESS IT!!!
__all__ = ["DesignerStateTracker", "LineGeometry", "DesignerWindow", "PatternCanvas"]


def __getattr__(name):
    if name == "PatternCanvas":
        from .canvas import PatternCanvas

        return PatternCanvas
    if name == "DesignerWindow":
        from .window import DesignerWindow

        return DesignerWindow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
