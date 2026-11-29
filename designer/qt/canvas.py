# Canvas helpers/associated UI code. this file mostly includes QT-facing logic
# handling drawing widgets and updating UI states described in /components/
#
# NOTE: A  significant portion of this code (canvas.py) was written prior to our lab's statement on AI,
# and thus it retains artefacts partially written by an LLM (Codex), we manually
# verified and read through the code for correctness.
#
#
# Please see our lab statement here: https://textiles.cs.cmu.edu/ai/
import math

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from ..components.layer.constants import LAYERS, LAYER_DEFAULT_VALUES
from ..components.layer.layer_data import LayerData
from ..components.layer.layer_edit_state import LayerEditState
from ..components.edit_history import EditHistory
from ..components.line.constants import (
    LINE_HANDLE_RADIUS,
    LINE_HIT_TOLERANCE,
    LINE_MODE_RASTER_ALPHA,
    LINE_OVERLAY_HALO_WIDTH,
    LINE_OVERLAY_WIDTH,
    LINE_SELECTED_OVERLAY_WIDTH,
    LINE_STITCHES,
    LINE_STITCH_VALUES,
)
from ..components.line.line_clipboard import LineClipboard
from ..components.line.line_geometry import LineGeometry
from ..components.line.line_gesture import LineGesture
from ..components.line.line_group_gesture import LineGroupGesture
from ..components.pattern.constants import GRAYSCALE, STITCHES
from ..components.pattern.pattern_value import PatternValue
from ..components.tool.constants import TOOLS
from ..components.tool.tool_type import ToolType
from ..components.selection.rectangle_gesture import RectangleGesture
from ..components.selection.section_clipboard import SectionClipboard
from ..components.selection.section_placement import SectionPlacement
from ..components.designer_state import DesignerStateTracker
from .qt_utils import event_position, rgba_image
from ..components.utils import (
    point_distance,
    point_segment_distance,
    shape_boundary_segments,
    stroke_spans,
)

# These Qt color objects belong to presentation, not the document's stored values.
STITCH_COLORS = {
    value: QtGui.QColor(color).getRgb() for _, value, color in STITCHES + LINE_STITCHES
}


class PatternCanvas(QtWidgets.QWidget):
    pattern_changed = QtCore.Signal()
    grid_position_changed = QtCore.Signal(int, int)
    line_selection_changed = QtCore.Signal()
    layer_changed = QtCore.Signal(str)
    design_changed = QtCore.Signal()
    history_changed = QtCore.Signal()
    dimensions_changed = QtCore.Signal()
    section_changed = QtCore.Signal()

    def __init__(self, width=50, height=50, parent=None, *, stitch_ratio=1.0):
        super().__init__(parent)
        self.state = DesignerStateTracker(height=height, width=width)
        self._active_layer = "pattern"
        self._layer_edits = {
            "pattern": LayerEditState(PatternValue.KNIT),
            "shape": LayerEditState(True),
            "colors": LayerEditState((0, 0, 0, 255)),
        }
        self._shape_outline_mask = None
        self._shape_outline_path = QtGui.QPainterPath()
        self._stitch_ratio = float(stitch_ratio)
        self.cell_size = 10.0
        self.origin = QtCore.QPointF()
        self._fit_view = True
        self._painting = False
        self._last_cell = None
        self._pan_position = None
        self._mouse_position = None
        self._line_gesture = None
        self._line_clipboard = LineClipboard()
        self._guide_clipboard = LineClipboard()
        self._history = EditHistory()
        self._section_clipboard = SectionClipboard()
        self._section_placement = None
        self._rectangle_drag = None
        self._preview_layer = None
        self._section_repeats = (1, 1)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 320)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.CrossCursor)
        self.setToolTip("Right-drag or middle-drag to pan; scroll to zoom.")
        self._refresh_image()

    # Canvas-facing accessors; the state owns the actual design data.
    @property
    def active_layer(self):
        return self._active_layer

    @property
    def active_layer_data(self):
        return self.state.layer(self.active_layer)

    @property
    def _edit(self):
        return self._layer_edits[self.active_layer]

    @property
    def drawing_value(self):
        return self._edit.value

    @property
    def stitch(self):
        return self._layer_edits["pattern"].value

    @stitch.setter
    def stitch(self, value):
        self._layer_edits["pattern"].value = value

    @property
    def _line_selection(self):
        return (
            self._edit.guide_selection
            if self.selected_tool == ToolType.GUIDE
            else self._edit.selection
        )

    @property
    def _editable_lines(self):
        return (
            self.active_layer_data.guides
            if self.selected_tool == ToolType.GUIDE
            else self.active_layer_data.lines
        )

    @property
    def _clipboard(self):
        return (
            self._guide_clipboard
            if self.selected_tool == ToolType.GUIDE
            else self._line_clipboard
        )

    @property
    def guides_visible(self):
        return self._edit.guides_visible

    def set_guides_visible(self, visible):
        if not visible and self.selected_tool == ToolType.GUIDE:
            self.cancel_gesture()
            self._edit.guide_selection.select_only(None)
        self._edit.guides_visible = visible
        self.line_selection_changed.emit()
        self.update()

    @property
    def can_undo(self):
        return bool(self._history.actions)

    @property
    def can_redo(self):
        return bool(self._history.redo_actions)

    def _begin_edit(self):
        self._history.begin(self.state, self.active_layer)

    def _finish_edit(self):
        self._history.commit(self.state)
        self.history_changed.emit()

    def undo(self):
        self.cancel_gesture()
        if self.can_undo:
            state, layer = self._history.undo(self.state, self.active_layer)
            self.set_design(state, reset_history=False, fit_view=False)
            self.set_active_layer(layer)
            self.history_changed.emit()

    def redo(self):
        self.cancel_gesture()
        if self.can_redo:
            state, layer = self._history.redo(self.state, self.active_layer)
            self.set_design(state, reset_history=False, fit_view=False)
            self.set_active_layer(layer)
            self.history_changed.emit()

    def set_active_layer(self, layer):
        if layer not in LAYERS:
            raise ValueError(f"Unknown layer: {layer}")
        if layer == self.active_layer:
            return
        self.cancel_gesture()
        self._pan_position = None
        self.setCursor(QtCore.Qt.CrossCursor)
        self._edit.width, self._edit.height = self.stitch_width, self.stitch_height
        self._active_layer = layer
        self.state.set_stitch_size(self._edit.width, self._edit.height)
        self._refresh_image()
        self.update()
        self.layer_changed.emit(layer)
        self.line_selection_changed.emit()

    @property
    def pixels(self):
        return self.state.active_pattern

    @property
    def rendered_pixels(self):
        return self.state.composite_pattern()

    @property
    def selected_tool(self):
        return self._edit.tool

    @selected_tool.setter
    def selected_tool(self, value):
        if value not in (tool[1] for tool in TOOLS):
            raise ValueError(f"Unknown tool: {value}")
        if value != self.selected_tool:
            self.cancel_gesture()
            self._edit.tool = ToolType(value)
            if (
                self.active_layer == "pattern"
                and value != ToolType.LINE
                and self.stitch in LINE_STITCH_VALUES
            ):
                self.stitch = PatternValue.INTERLOCK
            self.line_selection_changed.emit()
            self.update()

    @property
    def grid_width(self):
        return self.state.width

    @property
    def grid_height(self):
        return self.state.height

    @property
    def stitch_width(self):
        return self.state.stitch_width

    @property
    def stitch_height(self):
        return self.state.stitch_height

    @property
    def selected_line(self):
        return (
            self._selected_line()
            if self.selected_tool in (ToolType.LINE, ToolType.GUIDE)
            else None
        )

    @property
    def selected_lines(self):
        if self.selected_tool not in (ToolType.LINE, ToolType.GUIDE):
            return []
        return [
            self._editable_lines[index]
            for index in sorted(self._line_selection.indices)
        ]

    def _update_selected_lines(self, **changes):
        # The primary line fills the controls; changing a control edits the whole group.
        if self.selected_tool != ToolType.LINE:
            return
        self._begin_edit()
        changed = False
        for index in self._line_selection.indices:
            if self.state.update_line(self.active_layer, index, **changes):
                changed = True
        self._finish_edit()
        if changed:
            self._changed()

    def set_stitch(self, value):
        if self.active_layer != "pattern":
            raise ValueError("Use set_drawing_value() to edit shaping or colors.")
        self.set_drawing_value(value)

    def set_drawing_value(self, value):
        if (
            self.active_layer == "pattern"
            and self.selected_tool != ToolType.LINE
            and value in LINE_STITCH_VALUES
        ):
            raise ValueError("Fold values are available only in Line mode.")
        self.cancel_gesture()
        self._edit.value = value
        self._update_selected_lines(value=value)
        self.line_selection_changed.emit()

    def set_stitch_size(self, width, height):
        self.cancel_gesture()
        self.state.set_stitch_size(width, height)
        self._edit.width, self._edit.height = self.stitch_width, self.stitch_height
        self._update_selected_lines(
            width=self.stitch_width,
            height=self.stitch_height,
        )

    @property
    def stitch_ratio(self):
        return self._stitch_ratio

    @property
    def cell_width(self):
        return self.cell_size * self.stitch_ratio

    @property
    def cell_height(self):
        return self.cell_size

    def set_stitch_ratio(self, value):
        self._stitch_ratio = float(value)
        self.cancel_gesture()
        self.fit_canvas()

    def _display_lines(self, *, guides=False):
        # Swap a preview into a temporary list; don't edit the committed layer list.
        lines = list(
            self.active_layer_data.guides if guides else self.active_layer_data.lines
        )
        gesture = (
            self._line_gesture
            if guides == (self.selected_tool == ToolType.GUIDE)
            else None
        )
        if isinstance(gesture, LineGroupGesture):
            for index, preview in gesture.previews.items():
                lines[index] = preview
        elif gesture is not None:
            if gesture.index is None:
                lines.append(gesture.preview)
            else:
                lines[gesture.index] = gesture.preview
        return lines

    def _refresh_image(self):
        lines = self._display_lines()
        self._preview_layer = None
        preview = None
        if self._section_placement is not None:
            self._preview_layer = LayerData(
                self.active_layer_data.active_buffer(
                    self.grid_height, self.grid_width
                ).copy(),
                list(self.active_layer_data.lines),
            )
            self._section_placement.apply(
                self._preview_layer,
                self.grid_width,
                self.grid_height,
                LAYER_DEFAULT_VALUES[self.active_layer],
            )
            preview = self._preview_layer.composite(
                self.grid_height,
                self.grid_width,
                convert_folds=self.active_layer == "pattern",
            )
            lines = self._preview_layer.lines
        pattern = (
            preview
            if preview is not None and self.active_layer == "pattern"
            else self.state.composite_pattern(
                lines=lines if self.active_layer == "pattern" else None,
            )
        )
        gray = GRAYSCALE[pattern]
        shape = (
            preview
            if preview is not None and self.active_layer == "shape"
            else self.state.composite_shape(
                lines=lines if self.active_layer == "shape" else None,
            )
        )
        rgba = np.empty((*gray.shape, 4), dtype=np.uint8)
        rgba[..., :3] = gray[..., None]
        rgba[..., 3] = 255
        if self.active_layer == "shape":
            rgba[..., :3] = np.where(shape, 0, 255)[..., None]
        elif self.active_layer == "colors":
            colors = (
                preview
                if preview is not None
                else self.state.composite_colors(lines=lines)
            ).astype(np.uint32)
            alpha = colors[..., 3:4]
            rgba[..., :3] = (
                colors[..., :3] * alpha + rgba[..., :3] * (255 - alpha) + 127
            ) // 255
        self._image = rgba_image(rgba)
        line_rgba = rgba.copy()
        if self.active_layer == "pattern":
            line_rgba[..., 3] = LINE_MODE_RASTER_ALPHA
        for line in lines:
            for row, first, last in stroke_spans(
                line.start,
                line.end,
                self.grid_width,
                self.grid_height,
                stroke_width=line.width,
                stroke_height=line.height,
            ):
                # Keep the converted stitch color; only emphasize line opacity.
                line_rgba[row, first:last, 3] = 255
        self._line_mode_image = rgba_image(line_rgba)
        if self._shape_outline_mask is None or not np.array_equal(
            shape, self._shape_outline_mask
        ):
            path = QtGui.QPainterPath()
            for start, end in shape_boundary_segments(shape):
                path.moveTo(*start)
                path.lineTo(*end)
            self._shape_outline_mask = shape.copy()
            self._shape_outline_path = path

    def _changed(self):
        # The state stays Qt-free; the widget announces successful edits to the UI.
        self._refresh_image()
        self.update()
        self.pattern_changed.emit()
        self.design_changed.emit()

    def set_pattern(self, pixels):
        self.cancel_gesture()
        self._begin_edit()
        self.state.set_pattern(pixels)
        for edit in self._layer_edits.values():
            edit.selection.select_only(None)
            edit.guide_selection.select_only(None)
            edit.rectangle = None
        self._line_clipboard = LineClipboard()
        self._guide_clipboard = LineClipboard()
        self._finish_edit()
        self.fit_canvas()
        self.dimensions_changed.emit()
        self._changed()

    def set_design(self, state, *, reset_history=True, fit_view=True):
        self.cancel_gesture()
        for edit in self._layer_edits.values():
            edit.selection.select_only(None)
            edit.guide_selection.select_only(None)
            edit.rectangle = None
        self._line_clipboard = LineClipboard()
        self._guide_clipboard = LineClipboard()
        if reset_history:
            self._history.clear()
            self._section_clipboard = SectionClipboard()
        self._pan_position = None
        self.setCursor(QtCore.Qt.CrossCursor)
        self.state = state
        self.state.set_stitch_size(self._edit.width, self._edit.height)
        if fit_view:
            self.fit_canvas()
        else:
            self.update_mouse_position(self._mouse_position)
        self.dimensions_changed.emit()
        self._changed()
        self.line_selection_changed.emit()
        self.history_changed.emit()

    def set_layer_pixels(self, name, pixels):
        self.cancel_gesture()
        self._begin_edit()
        self.state.set_layer_pixels(name, pixels)
        self._layer_edits[name].selection.select_only(None)
        self._layer_edits[name].guide_selection.select_only(None)
        self._layer_edits[name].rectangle = None
        if self._line_clipboard.layer == name:
            self._line_clipboard = LineClipboard()
        if self._guide_clipboard.layer == name:
            self._guide_clipboard = LineClipboard()
        self._finish_edit()
        self._pan_position = None
        self.setCursor(QtCore.Qt.CrossCursor)
        self.set_active_layer(name)
        self.fit_canvas()
        self.dimensions_changed.emit()
        self._changed()
        self.line_selection_changed.emit()

    def resize_grid(self, width, height):
        self.cancel_gesture()
        self._begin_edit()
        self.state.resize(height=height, width=width)
        for edit in self._layer_edits.values():
            if edit.rectangle is not None:
                edit.rectangle = edit.rectangle.clipped(width, height)
        self._finish_edit()
        self.fit_canvas()
        self.dimensions_changed.emit()
        self._changed()

    def resize_to_selection(self):
        rectangle = self.section_rectangle
        if (
            self.selected_tool != ToolType.SELECT
            or rectangle is None
            or self._section_placement is not None
        ):
            return
        self.cancel_gesture()
        self._begin_edit()
        self.state.crop_to_rectangle(rectangle)
        self._finish_edit()
        self._section_clipboard = SectionClipboard()
        self.set_design(self.state, reset_history=False)

    def clear_active_layer(self):
        # Drop the preview first so releasing a drag can't recreate a cleared line.
        self.cancel_gesture()
        self._begin_edit()
        self.state.clear_layer(self.active_layer)
        self._edit.selection.select_only(None)
        self._edit.guide_selection.select_only(None)
        self._edit.rectangle = None
        self._finish_edit()
        self._changed()
        self.line_selection_changed.emit()

    def flatten_pattern_lines(self):
        self.cancel_gesture()
        self._begin_edit()
        if self.state.flatten_pattern_lines():
            self._layer_edits["pattern"].selection.select_only(None)
            self._changed()
        self._finish_edit()

    def flatten_active_lines(self):
        self.cancel_gesture()
        self._begin_edit()
        if self.state.flatten_layer(self.active_layer):
            self._edit.selection.select_only(None)
            self._changed()
        self._finish_edit()

    def clear_guides(self):
        self.cancel_gesture()
        self._begin_edit()
        self.active_layer_data.guides.clear()
        self._edit.guide_selection.select_only(None)
        self._finish_edit()
        self._changed()
        self.line_selection_changed.emit()

    def delete_selected_lines(self):
        # Delete this tool's selected lines or guides without touching pixels.
        if self.selected_tool not in (ToolType.LINE, ToolType.GUIDE):
            return
        self.cancel_gesture()
        self._begin_edit()
        if self.state.remove_lines(
            self.active_layer,
            self._line_selection.indices,
            guides=self.selected_tool == ToolType.GUIDE,
        ):
            # Deletion shifts list indices. Clear this selection before drawing again.
            # Persistent groups/undo can introduce stable geometry IDs later.
            self._line_selection.select_only(None)
            self._changed()
            self.line_selection_changed.emit()
        self._finish_edit()

    def send_selected_lines_to_back(self):
        if self.selected_tool != ToolType.LINE or not self.selected_lines:
            return
        self.cancel_gesture()
        self._begin_edit()
        self._line_selection.indices[:] = self.state.send_lines_to_back(
            self.active_layer,
            self._line_selection.indices,
        )
        self._finish_edit()
        self._changed()
        self.line_selection_changed.emit()

    def copy_selected_lines(self):
        if self.selected_lines:
            # Copy committed geometry, even if a drag preview is currently on screen.
            self._clipboard.copy(self.active_layer, self.selected_lines)

    def paste_lines(self):
        if self.selected_tool not in (ToolType.LINE, ToolType.GUIDE):
            return
        self.cancel_gesture()
        lines = self._clipboard.paste(self.active_layer)
        if not lines:
            return
        self._begin_edit()
        if self.selected_tool == ToolType.GUIDE:
            self._edit.guides_visible = True
        self._line_selection.select_only(None)
        for line in lines:
            self._line_selection.add(
                self.state.add_line(
                    self.active_layer,
                    line,
                    guides=self.selected_tool == ToolType.GUIDE,
                )
            )
        # New copies sit above the originals and become the selection for the next drag.
        self._finish_edit()
        self._changed()
        self.line_selection_changed.emit()

    @property
    def section_rectangle(self):
        return self._edit.rectangle

    @property
    def placing_section(self):
        return self._section_placement is not None

    @property
    def can_paste_section(self):
        return (
            self._section_clipboard.layer == self.active_layer
            and self._section_clipboard.section is not None
        )

    def copy_section(self):
        if self.section_rectangle is not None and self._section_placement is None:
            self._section_clipboard.copy(
                self.active_layer,
                self.state.capture_section(self.active_layer, self.section_rectangle),
                self.section_rectangle.origin,
            )
            self.section_changed.emit()

    def paste_section(self):
        if not self.can_paste_section:
            return
        self.cancel_gesture()
        x, y = self._section_clipboard.origin
        self._section_placement = SectionPlacement(
            self._section_clipboard.section, (x + 2, y + 2)
        )
        self._refresh_image()
        self.update()
        self.section_changed.emit()

    def stamp_section(self):
        rectangle = self.section_rectangle
        if rectangle is None or self._section_placement is not None:
            return
        self.cancel_gesture()
        self._section_placement = SectionPlacement(
            self.state.capture_section(self.active_layer, rectangle),
            rectangle.origin,
            repeats=self._section_repeats,
            stamping=True,
        )
        self._refresh_image()
        self.update()
        self.section_changed.emit()

    def set_section_repeats(self, x, y):
        self._section_repeats = (x, y)
        if self._section_placement is None:
            if (
                self.selected_tool == ToolType.SELECT
                and self.section_rectangle is not None
            ):
                self.stamp_section()
        elif self._section_placement.source is None:
            # Repeat controls preview copies immediately; Apply still commits them.
            self._section_placement.stamping = True
            self._section_placement.repeats = (x, y)
            self._refresh_image()
            self.update()

    def apply_section(self):
        placement = self._section_placement
        if placement is None:
            return
        self._section_placement = None
        self._rectangle_drag = None
        # Clicking an existing selection without moving it is only a selection action.
        if (
            placement.source is not None
            and placement.origin == placement.source.origin
            and not placement.angle % 360
        ):
            self._refresh_image()
            self.update()
            self.section_changed.emit()
            return
        self._begin_edit()
        self.state.place_section(self.active_layer, placement)
        self._edit.selection.select_only(None)
        self._edit.rectangle = placement.bounds.clipped(
            self.grid_width, self.grid_height
        )
        self._finish_edit()
        self._changed()
        self.line_selection_changed.emit()
        self.section_changed.emit()

    def erase_selected_section(self):
        if self._section_placement is not None:
            self.cancel_gesture()
            return
        rectangle = self.section_rectangle
        if rectangle is None:
            return
        self.cancel_gesture()
        self._begin_edit()
        self.state.erase_section(self.active_layer, rectangle)
        self._edit.selection.select_only(None)
        self._finish_edit()
        self._changed()
        self.line_selection_changed.emit()

    def _begin_rectangle(self, position, force_new=False):
        cell = self.cell_at(position)
        handle = self._rotation_handle()
        rotating = (
            handle is not None
            and self._point_distance(position, handle[1]) <= LINE_HANDLE_RADIUS + 3
        )
        if force_new and not rotating:
            self._section_placement = None
            self._rectangle_drag = RectangleGesture("select", cell, cell)
        elif rotating:
            if self._section_placement is None:
                rectangle = self.section_rectangle
                self._section_placement = SectionPlacement(
                    self.state.capture_section(self.active_layer, rectangle),
                    rectangle.origin,
                    source=rectangle,
                )
            placement = self._section_placement
            center = placement.rotation.center
            point = self.grid_position(position)
            self._rectangle_drag = RectangleGesture(
                "rotate",
                cell,
                cell,
                center=center,
                angle=placement.angle,
                pointer_angle=math.degrees(
                    math.atan2(point.y() - center[1], point.x() - center[0])
                ),
            )
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif self._section_placement is not None:
            placement = self._section_placement
            if not placement.bounds.contains(cell):
                placement.origin = cell
            self._rectangle_drag = RectangleGesture(
                "place", cell, cell, placement.origin
            )
        elif (
            self.section_rectangle is not None
            and self.section_rectangle.contains(cell)
            and not force_new
        ):
            rectangle = self.section_rectangle
            self._section_placement = SectionPlacement(
                self.state.capture_section(self.active_layer, rectangle),
                rectangle.origin,
                source=rectangle,
            )
            self._rectangle_drag = RectangleGesture(
                "move", cell, cell, rectangle.origin
            )
        else:
            self._rectangle_drag = RectangleGesture("select", cell, cell)
        self._refresh_image()
        self.update()
        self.section_changed.emit()

    def _update_rectangle(self, position, modifiers=QtCore.Qt.NoModifier):
        gesture = self._rectangle_drag
        gesture.current = self.cell_at(position)
        if gesture.mode in ("move", "place"):
            self._section_placement.origin = gesture.moved_origin
            self._refresh_image()
        elif gesture.mode == "rotate":
            point = self.grid_position(position)
            self._section_placement.angle = gesture.rotated_angle(
                (point.x(), point.y()),
                snap=bool(modifiers & QtCore.Qt.ShiftModifier),
            )
            self._refresh_image()
        self.update()

    def _finish_rectangle(self, position, modifiers=QtCore.Qt.NoModifier):
        self._update_rectangle(position, modifiers)
        gesture = self._rectangle_drag
        self._rectangle_drag = None
        if gesture.mode == "select":
            self._edit.rectangle = gesture.rectangle.clipped(
                self.grid_width, self.grid_height
            )
        elif gesture.mode == "lines":
            indices = [
                index
                for index, line in enumerate(self.active_layer_data.lines)
                if gesture.rectangle.contains_line(line)
            ]
            if not gesture.additive:
                self._edit.selection.select_only(None)
            for index in indices:
                self._edit.selection.add(index)
            self.line_selection_changed.emit()
        # Moves and rotations stay in the preview until Apply / Enter.
        self.setCursor(QtCore.Qt.CrossCursor)
        self._refresh_image()
        self.update()
        self.section_changed.emit()

    def cancel_gesture(self, *, keep_placement=False):
        # Drop temp edit.
        # Brush pixels are already committed; keep the whole drag as one action.
        self._finish_edit()
        self._painting = False
        self._last_cell = None
        self._line_gesture = None
        self._rectangle_drag = None
        self.setCursor(QtCore.Qt.CrossCursor)
        if not keep_placement:
            self._section_placement = None
        self._refresh_image()
        self.update()
        self.section_changed.emit()

    def fit_canvas(self):
        self._fit_view = True
        self.cell_size = min(
            128.0,
            max(1, self.width() - 32) / (self.grid_width * self.stitch_ratio),
            max(1, self.height() - 32) / self.grid_height,
        )
        self.origin = QtCore.QPointF(
            (self.width() - self.grid_width * self.cell_width) / 2,
            (self.height() - self.grid_height * self.cell_height) / 2,
        )
        self.update()
        self.update_mouse_position(self._mouse_position)

    def grid_position(self, position):
        offset = position - self.origin
        return QtCore.QPointF(
            offset.x() / self.cell_width, offset.y() / self.cell_height
        )

    def cell_at(self, position):
        point = self.grid_position(position)
        return math.floor(point.x()), math.floor(point.y())

    def update_mouse_position(self, position):
        self._mouse_position = position
        if position is not None and QtCore.QRectF(self.rect()).contains(position):
            col, row = self.cell_at(position)
            if 0 <= col < self.grid_width and 0 <= row < self.grid_height:
                self.grid_position_changed.emit(col, row)
                return
        self.grid_position_changed.emit(-1, -1)

    def zoom_at(self, position, factor):
        anchor = self.grid_position(position)
        # Large imported grids can initially fit at less than one screen pixel/cell.
        self.cell_size = min(128.0, max(0.05, self.cell_size * factor))
        self.origin = position - QtCore.QPointF(
            anchor.x() * self.cell_width,
            anchor.y() * self.cell_height,
        )
        self._fit_view = False
        self.update()
        self.update_mouse_position(self._mouse_position)

    def pan_by(self, delta):
        self.origin += delta
        self._fit_view = False
        self.update()
        self.update_mouse_position(self._mouse_position)

    def paint_to(self, position):
        cell = self.cell_at(position)
        self._begin_edit()
        changed = self.state.paint_layer_segment(
            self.active_layer,
            self._last_cell or cell,
            cell,
            self.drawing_value,
        )
        self._last_cell = cell
        if changed:
            self._changed()
        if not self._painting:
            self._finish_edit()

    def fill_at(self, position):
        self._begin_edit()
        if self.state.flood_fill_layer(
            self.active_layer, self.cell_at(position), self.drawing_value
        ):
            self._changed()
        self._finish_edit()

    def _cell_center(self, cell):
        return self.origin + QtCore.QPointF(
            (cell[0] + 0.5) * self.cell_width,
            (cell[1] + 0.5) * self.cell_height,
        )

    def _selected_line(self):
        index = self._line_selection.primary
        if index is not None:
            return self._editable_lines[index]
        return None

    @staticmethod
    def _point_distance(first, second):
        return point_distance((first.x(), first.y()), (second.x(), second.y()))

    def _hit_line(self, position):
        cell = self.cell_at(position)
        for index in range(len(self._editable_lines) - 1, -1, -1):
            line = self._editable_lines[index]
            if self.selected_tool == ToolType.LINE and line.contains_cell(cell):
                return index
            start, end = self._cell_center(line.start), self._cell_center(line.end)
            # Hit tolerance stays in screen pixels even when the grid is zoomed.
            if (
                point_segment_distance(
                    (position.x(), position.y()),
                    (start.x(), start.y()),
                    (end.x(), end.y()),
                )
                <= LINE_HIT_TOLERANCE
            ):
                return index
        return None

    def _begin_line(self, position, force_new=False, additive=False):
        cell = self.cell_at(position)
        if self.selected_tool == ToolType.GUIDE:
            self._edit.guides_visible = True
        elif not (0 <= cell[0] < self.grid_width and 0 <= cell[1] < self.grid_height):
            if not additive:
                self._line_selection.select_only(None)
            self.line_selection_changed.emit()
            self.update()
            return

        mode, index = "draw", None
        selected = self._selected_line()
        if not force_new:
            # Only a single selection gets handles. Ctrl always picks whole lines,
            # including at endpoints, so adding a line doesn't accidentally resize it.
            if (
                selected is not None
                and len(self._line_selection.indices) == 1
                and not additive
            ):
                for endpoint in ("start", "end"):
                    if (
                        self._point_distance(
                            position, self._cell_center(getattr(selected, endpoint))
                        )
                        <= LINE_HIT_TOLERANCE
                    ):
                        mode, index = endpoint, self._line_selection.primary
                        break
            if index is None:
                index = self._hit_line(position)
                if index is not None:
                    mode = "move"

        if mode == "move":
            already_selected = index in self._line_selection.indices
            if not additive and not already_selected:
                self._line_selection.select_only(index)
            else:
                self._line_selection.add(index)
            # Wait until release to toggle an existing member off. That leaves the
            # whole selection available if this turns out to be a Ctrl-drag instead.
            self._line_gesture = LineGroupGesture(
                cell,
                {
                    item: self._editable_lines[item]
                    for item in self._line_selection.indices
                },
                toggle_on_click=index if additive and already_selected else None,
            )
        elif index is not None:
            original = self._editable_lines[index]
            self._line_gesture = LineGesture(mode, cell, original, index, original)
        elif additive and not force_new:
            # Ctrl-clicking empty space keeps the current group and doesn't draw.
            return
        else:
            self._line_selection.select_only(None)
            preview = LineGeometry(
                cell,
                cell,
                self.drawing_value,
                width=1 if self.selected_tool == ToolType.GUIDE else self.stitch_width,
                height=(
                    1 if self.selected_tool == ToolType.GUIDE else self.stitch_height
                ),
            )
            self._line_gesture = LineGesture("draw", cell, preview)
        # Gestures own copies. Cancelling a drag leaves the document untouched.
        self.line_selection_changed.emit()
        self._refresh_image()
        self.update()

    def _update_line_preview(self, position):
        if self._line_gesture is None:
            return
        self._line_gesture.update(self.cell_at(position))
        self._refresh_image()
        self.update()

    def _finish_line(self, position):
        self._update_line_preview(position)
        gesture = self._line_gesture
        if gesture is None:
            return
        self._begin_edit()
        guides = self.selected_tool == ToolType.GUIDE
        # One release commits one edit. Previews never go through the state API.
        if isinstance(gesture, LineGroupGesture):
            changed = False
            if gesture.toggle_on_click is not None and not gesture.moved:
                self._line_selection.toggle(gesture.toggle_on_click)
            else:
                for index, preview in gesture.previews.items():
                    if self.state.update_line(
                        self.active_layer,
                        index,
                        guides=guides,
                        start=preview.start,
                        end=preview.end,
                    ):
                        changed = True
        elif gesture.index is None:
            index = self.state.add_line(
                self.active_layer, gesture.preview, guides=guides
            )
            self._line_selection.select_only(index)
            changed = True
        else:
            changed = self.state.update_line(
                self.active_layer,
                gesture.index,
                guides=guides,
                start=gesture.preview.start,
                end=gesture.preview.end,
            )
        self.cancel_gesture()
        if changed:
            self._changed()
        self.line_selection_changed.emit()

    def mousePressEvent(self, event):
        position = event_position(event)
        self.update_mouse_position(position)
        if event.button() == QtCore.Qt.MiddleButton or (
            event.button() == QtCore.Qt.RightButton
            and not (
                self.selected_tool == ToolType.LINE
                and event.modifiers() & QtCore.Qt.ShiftModifier
            )
        ):
            self.cancel_gesture(keep_placement=True)
            self._pan_position = position
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif event.button() == QtCore.Qt.LeftButton:
            self.setFocus(QtCore.Qt.MouseFocusReason)
            self.cancel_gesture(keep_placement=self.selected_tool == ToolType.SELECT)
            if self.selected_tool == ToolType.SELECT:
                self._begin_rectangle(
                    position,
                    force_new=bool(event.modifiers() & QtCore.Qt.ShiftModifier),
                )
            elif self.selected_tool in (ToolType.LINE, ToolType.GUIDE):
                self._begin_line(
                    position,
                    force_new=bool(event.modifiers() & QtCore.Qt.ShiftModifier),
                    additive=bool(event.modifiers() & QtCore.Qt.ControlModifier),
                )
            elif self.selected_tool == ToolType.BUCKET:
                self.fill_at(position)
            else:
                self._painting = True
                self.paint_to(position)
        elif (
            event.button() == QtCore.Qt.RightButton
            and self.selected_tool == ToolType.LINE
        ):
            self.setFocus(QtCore.Qt.MouseFocusReason)
            self.cancel_gesture()
            cell = self.cell_at(position)
            self._rectangle_drag = RectangleGesture(
                "lines",
                cell,
                cell,
                additive=bool(event.modifiers() & QtCore.Qt.ControlModifier),
            )
            self.update()
        else:
            event.ignore()
            return
        event.accept()

    def mouseMoveEvent(self, event):
        position = event_position(event)
        self._mouse_position = position
        if self._pan_position is not None:
            self.pan_by(position - self._pan_position)
            self._pan_position = position
        elif self._rectangle_drag is not None and event.buttons() & (
            QtCore.Qt.LeftButton | QtCore.Qt.RightButton
        ):
            self._update_rectangle(position, event.modifiers())
        elif event.buttons() & QtCore.Qt.LeftButton:
            if self._line_gesture is not None:
                self._update_line_preview(position)
            elif self._painting:
                self.paint_to(position)
        elif self.selected_tool == ToolType.SELECT:
            handle = self._rotation_handle()
            hovering = (
                handle is not None
                and self._point_distance(position, handle[1]) <= LINE_HANDLE_RADIUS + 3
            )
            self.setCursor(
                QtCore.Qt.OpenHandCursor if hovering else QtCore.Qt.CrossCursor
            )
        self.update_mouse_position(position)
        event.accept()

    def mouseReleaseEvent(self, event):
        self.update_mouse_position(event_position(event))
        if (
            event.button() in (QtCore.Qt.MiddleButton, QtCore.Qt.RightButton)
            and self._pan_position is not None
        ):
            self._pan_position = None
            self.setCursor(QtCore.Qt.CrossCursor)
        elif event.button() == QtCore.Qt.LeftButton:
            if self._rectangle_drag is not None:
                self._finish_rectangle(event_position(event), event.modifiers())
            elif self._line_gesture is not None:
                self._finish_line(event_position(event))
            elif self._painting:
                self.paint_to(event_position(event))
            self._painting = False
            self._last_cell = None
            self._finish_edit()
        elif (
            event.button() == QtCore.Qt.RightButton and self._rectangle_drag is not None
        ):
            self._finish_rectangle(event_position(event), event.modifiers())
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self.cancel_gesture()
            if self.selected_tool == ToolType.SELECT:
                self._edit.rectangle = None
                self.section_changed.emit()
                self.update()
            event.accept()
        elif event.matches(QtGui.QKeySequence.Undo):
            self.undo()
            event.accept()
        elif event.matches(QtGui.QKeySequence.Redo):
            self.redo()
            event.accept()
        elif self.selected_tool == ToolType.SELECT:
            if event.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
                self.erase_selected_section()
            elif event.matches(QtGui.QKeySequence.Copy):
                self.copy_section()
            elif event.matches(QtGui.QKeySequence.Paste):
                self.paste_section()
            elif event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self.apply_section()
            else:
                super().keyPressEvent(event)
                return
            event.accept()
        elif self.selected_tool in (ToolType.LINE, ToolType.GUIDE):
            # Keep these on the canvas, so Ctrl+C / Backspace still edit text when
            # a spinbox or another input has focus. Other tools don't consume them.
            if event.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
                self.delete_selected_lines()
            elif event.matches(QtGui.QKeySequence.Copy):
                self.copy_selected_lines()
            elif event.matches(QtGui.QKeySequence.Paste):
                self.paste_lines()
            else:
                super().keyPressEvent(event)
                return
            event.accept()
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event):
        self.cancel_gesture(keep_placement=True)
        super().focusOutEvent(event)

    def wheelEvent(self, event):
        self._mouse_position = event_position(event)
        delta = event.angleDelta().y()
        if delta:
            self.zoom_at(self._mouse_position, 1.2 ** (max(-10, min(10, delta / 120))))
        else:
            self.update_mouse_position(self._mouse_position)
        event.accept()

    def leaveEvent(self, event):
        self.update_mouse_position(None)
        super().leaveEvent(event)

    def resizeEvent(self, event):
        if self._fit_view:
            self.fit_canvas()
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#d9dde1"))
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, False)
        rect = QtCore.QRectF(
            self.origin.x(),
            self.origin.y(),
            self.grid_width * self.cell_width,
            self.grid_height * self.cell_height,
        )
        painter.drawImage(
            rect,
            (
                self._line_mode_image
                if self.selected_tool == ToolType.LINE
                else self._image
            ),
        )
        painter.setPen(QtGui.QPen(QtGui.QColor("#6d747b"), 1))
        painter.drawRect(rect)
        if min(self.cell_width, self.cell_height) >= 8:
            painter.setPen(QtGui.QPen(QtGui.QColor(100, 110, 120, 90), 1))
            # Only draw grid lines that intersect the viewport.
            left = max(0, math.ceil(-self.origin.x() / self.cell_width))
            right = min(
                self.grid_width,
                math.floor((self.width() - self.origin.x()) / self.cell_width),
            )
            top = max(0, math.ceil(-self.origin.y() / self.cell_height))
            bottom = min(
                self.grid_height,
                math.floor((self.height() - self.origin.y()) / self.cell_height),
            )
            for col in range(left, right + 1):
                x = self.origin.x() + col * self.cell_width
                painter.drawLine(
                    QtCore.QPointF(x, rect.top()), QtCore.QPointF(x, rect.bottom())
                )
            for row in range(top, bottom + 1):
                y = self.origin.y() + row * self.cell_height
                painter.drawLine(
                    QtCore.QPointF(rect.left(), y), QtCore.QPointF(rect.right(), y)
                )
        painter.save()
        painter.setClipRect(rect.adjusted(-2, -2, 2, 2))
        transform = QtGui.QTransform()
        transform.translate(self.origin.x(), self.origin.y())
        transform.scale(self.cell_width, self.cell_height)
        outline = transform.map(self._shape_outline_path)
        for color, width in (("black", 3), ("white", 1)):
            pen = QtGui.QPen(QtGui.QColor(color), width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(outline)
        painter.restore()
        self._draw_line_overlays(painter, rect)
        if self.guides_visible:
            self._draw_line_overlays(painter, rect, guides=True)
        self._draw_rectangle_overlay(painter)

    def _section_outline(self):
        if self.selected_tool != ToolType.SELECT:
            return None
        if self._section_placement is not None:
            corners = self._section_placement.rotation.corners
        elif self.section_rectangle is not None:
            rect = self.section_rectangle
            corners = (
                (rect.left, rect.top),
                (rect.right, rect.top),
                (rect.right, rect.bottom),
                (rect.left, rect.bottom),
            )
        else:
            return None
        return QtGui.QPolygonF(
            [
                self.origin + QtCore.QPointF(x * self.cell_width, y * self.cell_height)
                for x, y in corners
            ]
        )

    def _rotation_handle(self):
        polygon = self._section_outline()
        if polygon is None:
            return None
        top = (polygon[0] + polygon[1]) / 2
        center = polygon.boundingRect().center()
        outward = top - center
        knob = top + outward * (24 / math.hypot(outward.x(), outward.y()))
        return top, knob

    def _draw_rectangle_overlay(self, painter):
        rectangle = None
        polygon = None
        show_handle = False
        if self._rectangle_drag is not None and self._rectangle_drag.mode in (
            "select",
            "lines",
        ):
            rectangle = self._rectangle_drag.rectangle
            if self._rectangle_drag.mode == "select":
                rectangle = rectangle.clipped(self.grid_width, self.grid_height)
        elif self.selected_tool == ToolType.SELECT:
            polygon = self._section_outline()
            show_handle = polygon is not None
        if rectangle is None and polygon is None:
            return
        if polygon is None:
            polygon = QtGui.QPolygonF(
                QtCore.QRectF(
                    self.origin.x() + rectangle.left * self.cell_width,
                    self.origin.y() + rectangle.top * self.cell_height,
                    rectangle.width * self.cell_width,
                    rectangle.height * self.cell_height,
                )
            )
        painter.save()
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor("white"), 3))
        painter.drawPolygon(polygon)
        painter.setPen(QtGui.QPen(QtGui.QColor("#0078d4"), 1, QtCore.Qt.DashLine))
        painter.drawPolygon(polygon)
        if show_handle:
            top, knob = self._rotation_handle()
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            painter.setPen(QtGui.QPen(QtGui.QColor("#0078d4"), 1))
            painter.drawLine(top, knob)
            painter.setBrush(QtGui.QColor("white"))
            painter.drawEllipse(knob, LINE_HANDLE_RADIUS, LINE_HANDLE_RADIUS)
        painter.restore()

    def _draw_line_overlays(self, painter, rect, *, guides=False):
        lines = (
            self._preview_layer.lines
            if not guides and self._preview_layer is not None
            else self._display_lines(guides=guides)
        )
        editing = self.selected_tool == (ToolType.GUIDE if guides else ToolType.LINE)
        selected = set(self._line_selection.indices) if editing else set()
        if editing and isinstance(self._line_gesture, LineGesture):
            index = self._line_gesture.index
            selected = {len(lines) - 1 if index is None else index}
        painter.save()
        if not guides:
            painter.setClipRect(rect)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        # Draw the selection last so it stays distinguishable at intersections.
        order = [index for index in range(len(lines)) if index not in selected]
        order.extend(index for index in range(len(lines)) if index in selected)
        for index in order:
            line = lines[index]
            is_selected = index in selected
            if guides:
                color = QtGui.QColor("#ffbf47")
            elif self.active_layer == "pattern":
                color = QtGui.QColor(*STITCH_COLORS[line.value])
            elif self.active_layer == "shape":
                color = QtGui.QColor("black" if line.value else "white")
            else:
                color = (
                    QtGui.QColor(*line.value)
                    if line.value[3]
                    else QtGui.QColor("#555555")
                )
            color.setAlpha(110 if guides and not is_selected else 255)
            start, end = self._cell_center(line.start), self._cell_center(line.end)
            width = LINE_SELECTED_OVERLAY_WIDTH if is_selected else LINE_OVERLAY_WIDTH
            if guides:
                width += 2
            brightness = (
                0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
            )
            halo = QtGui.QColor("white" if brightness < 128 else "black")
            halo.setAlpha(color.alpha())
            painter.setPen(QtGui.QPen(halo, width + LINE_OVERLAY_HALO_WIDTH))
            painter.drawLine(start, end)
            painter.setPen(QtGui.QPen(color, width))
            painter.drawLine(start, end)
            # Group dragging moves whole lines. Handles return when only one is selected.
            if is_selected and len(selected) == 1:
                painter.setPen(QtGui.QPen(color, 1))
                painter.setBrush(QtGui.QColor("white"))
                for point in (start, end):
                    painter.drawEllipse(point, LINE_HANDLE_RADIUS, LINE_HANDLE_RADIUS)
        painter.restore()
