# Design tool canvas logic and widget instatiation.
# I.e. "cell-based drawing tool manager" built on Qt.
# TODO: Consider using https://doc.qt.io/qt-6/qtcanvaspainter-index.html ?

from dataclasses import replace
import math

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from .designer_state import DesignerStateTracker, LINE_STITCH_VALUES, LineGeometry, stroke_spans
from .pattern import GRAYSCALE, LINE_STITCHES, STITCHES


TOOLS = [
    ("Stitch", 0, "\U0001F58C"),
    ("Line", 1, "\U0001FBB0" ),
    # To be added:
    #("Bucket", 2, "\U0001FAA3"),
    # ("Selection", 3, "\U0001FBF0"),
    # ("Guides", 4, "\U0001F4CF")
]

# Keep the raster visible as context while editing lines.
LINE_MODE_RASTER_ALPHA = 166  # 65% opacity
STITCH_COLORS = {
    value: QtGui.QColor(color).getRgb() for _, value, color in STITCHES + LINE_STITCHES
}

def event_position(event):
    return QtCore.QPointF(event.position() if hasattr(event, "position") else event.pos())


class PatternCanvas(QtWidgets.QWidget):
    pattern_changed = QtCore.Signal()
    grid_position_changed = QtCore.Signal(int, int)
    line_selection_changed = QtCore.Signal()

    def __init__(self, width=50, height=50, parent=None, *, stitch_ratio=1.0):
        super().__init__(parent)
        stitch_ratio = self._validate_stitch_ratio(stitch_ratio)
        self.state = DesignerStateTracker(height=height, width=width)
        self.stitch = 0
        self._selected_tool = TOOLS[0][1] # Default 'Stitch'
        self._stitch_ratio = stitch_ratio
        self.cell_size = 10.0
        self.origin = QtCore.QPointF()
        self._fit_view = True
        self._painting = False
        self._last_cell = None
        self._pan_position = None
        self._mouse_position = None
        self._selected_line_index = None
        self._line_preview = None
        self._line_edit_index = None
        self._line_drag_mode = None
        self._line_drag_anchor = None
        self._line_original = None
        self.setMouseTracking(True)
        self.setMinimumSize(360, 320)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.CrossCursor)
        self._refresh_image()

    # Indexable properties: i.e. canvas.pixel; canvas.grid_width... 
    @property
    def pixels(self):
        return self.state.active_pattern

    @property
    def rendered_pixels(self):
        return self.state.composite_pattern()

    @property
    def selected_tool(self):
        return self._selected_tool

    @selected_tool.setter
    def selected_tool(self, value):
        if value not in (tool[1] for tool in TOOLS):
            raise ValueError(f"Unknown tool: {value}")
        if value != self._selected_tool:
            self.cancel_gesture()
            self._selected_tool = value
            if value != 1 and self.stitch in LINE_STITCH_VALUES:
                self.stitch = 1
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
        """The selected line while the Line tool is active."""
        return self._selected_line() if self.selected_tool == 1 else None

    def set_stitch(self, value):
        """Assign a stitch to future strokes and the selected editable line."""
        if value not in STITCH_COLORS or (self.selected_tool != 1 and value in LINE_STITCH_VALUES):
            raise ValueError("This stitch type is not available for the selected tool.")
        self.cancel_gesture()
        self.stitch = value
        line = self.selected_line
        if line is not None and line.value != value:
            line.value = value
            self._changed()

    def set_stitch_size(self, width, height):
        self.cancel_gesture()
        self.state.set_stitch_size(width, height)
        line = self.selected_line
        if line is not None and (line.width, line.height) != (width, height):
            line.width, line.height = self.stitch_width, self.stitch_height
            self._changed()

    @property
    def stitch_ratio(self):
        return self._stitch_ratio

    @property
    def cell_width(self):
        return self.cell_size * self.stitch_ratio

    @property
    def cell_height(self):
        return self.cell_size

    @staticmethod
    def _validate_stitch_ratio(value):
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Stitch ratio must be a finite positive width/height ratio.")
        return value

    def set_stitch_ratio(self, value):
        self._stitch_ratio = self._validate_stitch_ratio(value)
        self.cancel_gesture()
        self.fit_canvas()

    def _refresh_image(self):
        lines = None
        if self._line_preview is not None:
            lines = list(self.state.pattern.lines)
            if self._line_edit_index is None:
                lines.append(self._line_preview)
            else:
                lines[self._line_edit_index] = self._line_preview
        gray = np.ascontiguousarray(GRAYSCALE[self.state.composite_pattern(lines=lines)])
        self._image = QtGui.QImage(
            gray.data, self.grid_width, self.grid_height, gray.strides[0],
            QtGui.QImage.Format_Grayscale8,
        ).copy()
        rgba = np.empty((*gray.shape, 4), dtype=np.uint8)
        rgba[..., :3] = gray[..., None]
        rgba[..., 3] = LINE_MODE_RASTER_ALPHA
        for line in self.state.pattern.lines if lines is None else lines:
            for row, first, last in stroke_spans(
                line.start, line.end, self.grid_width, self.grid_height,
                stroke_width=line.width, stroke_height=line.height,
            ):
                # Keep the converted stitch color; only emphasize line opacity.
                rgba[row, first:last, 3] = 255
        self._line_mode_image = QtGui.QImage(
            rgba.data, self.grid_width, self.grid_height, rgba.strides[0],
            QtGui.QImage.Format_RGBA8888,
        ).copy()

    def _changed(self):
        self._refresh_image()
        self.update()
        self.pattern_changed.emit()

    def set_pattern(self, pixels):
        self.state.set_pattern(pixels)
        self._selected_line_index = None
        self.cancel_gesture()
        self.fit_canvas()
        self._changed()

    def resize_grid(self, width, height):
        self.state.resize(height=height, width=width)
        self.cancel_gesture()
        self.fit_canvas()
        self._changed()

    def flatten_pattern_lines(self):
        self.cancel_gesture()
        if self.state.flatten_pattern_lines():
            self._selected_line_index = None
            self._changed()

    def cancel_gesture(self):
        self._painting = False
        self._last_cell = None
        self._line_preview = None
        self._line_edit_index = None
        self._line_drag_mode = None
        self._line_drag_anchor = None
        self._line_original = None
        self._refresh_image()
        self.update()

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
        return QtCore.QPointF(offset.x() / self.cell_width, offset.y() / self.cell_height)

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
            anchor.x() * self.cell_width, anchor.y() * self.cell_height,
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
        changed = self.state.paint_segment(self._last_cell or cell, cell, self.stitch)
        self._last_cell = cell
        if changed:
            self._changed()

    def _cell_center(self, cell):
        return self.origin + QtCore.QPointF(
            (cell[0] + 0.5) * self.cell_width,
            (cell[1] + 0.5) * self.cell_height,
        )

    def _selected_line(self):
        if self._selected_line_index is not None and self._selected_line_index < len(self.state.pattern.lines):
            return self.state.pattern.lines[self._selected_line_index]
        return None

    @staticmethod
    def _point_distance(first, second):
        return math.hypot(first.x() - second.x(), first.y() - second.y())

    def _hit_line(self, position):
        cell = self.cell_at(position)
        for index in range(len(self.state.pattern.lines) - 1, -1, -1):
            line = self.state.pattern.lines[index]
            if line.contains_cell(cell):
                return index
            start, end = self._cell_center(line.start), self._cell_center(line.end)
            dx, dy = end.x() - start.x(), end.y() - start.y()
            length_squared = dx * dx + dy * dy
            fraction = 0 if length_squared == 0 else max(0, min(1,
                ((position.x() - start.x()) * dx + (position.y() - start.y()) * dy) / length_squared,
            ))
            closest = start + QtCore.QPointF(dx * fraction, dy * fraction)
            if self._point_distance(position, closest) <= 6:
                return index
        return None

    def _begin_line(self, position, force_new=False):
        cell = self.cell_at(position)
        if not (0 <= cell[0] < self.grid_width and 0 <= cell[1] < self.grid_height):
            self._selected_line_index = None
            self.line_selection_changed.emit()
            self.update()
            return

        mode, index = "draw", None
        selected = self._selected_line()
        if not force_new:
            if selected is not None:
                for endpoint in ("start", "end"):
                    if self._point_distance(position, self._cell_center(getattr(selected, endpoint))) <= 6:
                        mode, index = endpoint, self._selected_line_index
                        break
            if index is None:
                index = self._hit_line(position)
                if index is not None:
                    mode = "move"

        self._selected_line_index = index
        self._line_edit_index = index
        self._line_drag_mode = mode
        self._line_drag_anchor = cell
        self._line_original = None if index is None else replace(self.state.pattern.lines[index])
        self._line_preview = (
            LineGeometry(
                cell, cell, self.stitch, width=self.stitch_width, height=self.stitch_height,
            ) if index is None else replace(self._line_original)
        )
        self.line_selection_changed.emit()
        self._refresh_image()
        self.update()

    def _update_line_preview(self, position):
        if self._line_preview is None:
            return
        cell = self.cell_at(position)
        if self._line_drag_mode == "draw":
            self._line_preview = replace(self._line_preview, end=cell)
        elif self._line_drag_mode in ("start", "end"):
            endpoint = getattr(self._line_original, self._line_drag_mode)
            moved = (
                endpoint[0] + cell[0] - self._line_drag_anchor[0],
                endpoint[1] + cell[1] - self._line_drag_anchor[1],
            )
            self._line_preview = replace(self._line_original, **{self._line_drag_mode: moved})
        else:
            dx, dy = cell[0] - self._line_drag_anchor[0], cell[1] - self._line_drag_anchor[1]
            self._line_preview = replace(
                self._line_original,
                start=(self._line_original.start[0] + dx, self._line_original.start[1] + dy),
                end=(self._line_original.end[0] + dx, self._line_original.end[1] + dy),
            )
        self._refresh_image()
        self.update()

    def _finish_line(self, position):
        self._update_line_preview(position)
        line, index = self._line_preview, self._line_edit_index
        changed = line != self._line_original
        if index is None:
            self._selected_line_index = len(self.state.pattern.lines)
            self.state.pattern.lines.append(line)
        elif changed:
            # Keep the committed object stable for clients holding a reference to it.
            committed = self.state.pattern.lines[index]
            committed.start, committed.end = line.start, line.end
        self.cancel_gesture()
        if changed:
            self._changed()

    def mousePressEvent(self, event):
        position = event_position(event)
        self.update_mouse_position(position)
        if event.button() == QtCore.Qt.MiddleButton:
            self.cancel_gesture()
            self._pan_position = position
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif event.button() == QtCore.Qt.LeftButton:
            self.setFocus(QtCore.Qt.MouseFocusReason)
            self.cancel_gesture()
            if self.selected_tool == 1:
                self._begin_line(position, bool(event.modifiers() & QtCore.Qt.ShiftModifier))
            else:
                self._painting = True
                self.paint_to(position)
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
        elif event.buttons() & QtCore.Qt.LeftButton:
            if self._line_preview is not None:
                self._update_line_preview(position)
            elif self._painting:
                self.paint_to(position)
        self.update_mouse_position(position)
        event.accept()

    def mouseReleaseEvent(self, event):
        self.update_mouse_position(event_position(event))
        if event.button() == QtCore.Qt.MiddleButton:
            self._pan_position = None
            self.setCursor(QtCore.Qt.CrossCursor)
        elif event.button() == QtCore.Qt.LeftButton:
            if self._line_preview is not None:
                self._finish_line(event_position(event))
            elif self._painting:
                self.paint_to(event_position(event))
            self._painting = False
            self._last_cell = None
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self.cancel_gesture()
            event.accept()
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event):
        self.cancel_gesture()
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
            self.origin.x(), self.origin.y(),
            self.grid_width * self.cell_width, self.grid_height * self.cell_height,
        )
        painter.drawImage(rect, self._line_mode_image if self.selected_tool == 1 else self._image)
        painter.setPen(QtGui.QPen(QtGui.QColor("#6d747b"), 1))
        painter.drawRect(rect)
        if min(self.cell_width, self.cell_height) >= 8:
            painter.setPen(QtGui.QPen(QtGui.QColor(100, 110, 120, 90), 1))
            # Only draw grid lines that intersect the viewport.
            left = max(0, math.ceil(-self.origin.x() / self.cell_width))
            right = min(self.grid_width, math.floor((self.width() - self.origin.x()) / self.cell_width))
            top = max(0, math.ceil(-self.origin.y() / self.cell_height))
            bottom = min(self.grid_height, math.floor((self.height() - self.origin.y()) / self.cell_height))
            for col in range(left, right + 1):
                x = self.origin.x() + col * self.cell_width
                painter.drawLine(QtCore.QPointF(x, rect.top()), QtCore.QPointF(x, rect.bottom()))
            for row in range(top, bottom + 1):
                y = self.origin.y() + row * self.cell_height
                painter.drawLine(QtCore.QPointF(rect.left(), y), QtCore.QPointF(rect.right(), y))
        if self.selected_tool == 1:
            line = self._line_preview if self._line_preview is not None else self._selected_line()
            if line is not None:
                painter.setClipRect(rect)
                painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
                pen = QtGui.QPen(QtGui.QColor(*STITCH_COLORS[line.value]), 1, QtCore.Qt.DashLine)
                painter.setPen(pen)
                start, end = self._cell_center(line.start), self._cell_center(line.end)
                painter.drawLine(start, end)
                pen.setStyle(QtCore.Qt.SolidLine)
                painter.setPen(pen)
                painter.setBrush(QtGui.QColor("white"))
                for point in (start, end):
                    painter.drawEllipse(point, 4, 4)
