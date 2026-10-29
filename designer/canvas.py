# Design toool canvas logic
import math

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from .pattern import GRAYSCALE, validate_grid


def event_position(event):
    return QtCore.QPointF(event.position() if hasattr(event, "position") else event.pos())


def line_cells(start, end):
    """Bresenham cells connecting two integer grid coordinates."""
    x, y = start
    x1, y1 = end
    dx, dy = abs(x1 - x), -abs(y1 - y)
    sx, sy = (1 if x < x1 else -1), (1 if y < y1 else -1)
    error = dx + dy
    while True:
        yield x, y
        if x == x1 and y == y1:
            return
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


def clipped_cells(start, end, width, height):
    """Clip a stroke before rasterizing so even far-away mouse positions are cheap."""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    enter, leave = 0.0, 1.0
    for direction, distance in (
        (-dx, x + 0.5), (dx, width - 0.5 - x),
        (-dy, y + 0.5), (dy, height - 0.5 - y),
    ):
        if direction == 0:
            if distance < 0:
                return
        elif direction < 0:
            enter = max(enter, distance / direction)
        else:
            leave = min(leave, distance / direction)
        if enter > leave:
            return

    def cell_at_fraction(fraction):
        return (
            max(0, min(width - 1, math.floor(x + fraction * dx + 0.5))),
            max(0, min(height - 1, math.floor(y + fraction * dy + 0.5))),
        )

    yield from line_cells(cell_at_fraction(enter), cell_at_fraction(leave))


class PatternCanvas(QtWidgets.QWidget):
    pattern_changed = QtCore.Signal()
    grid_position_changed = QtCore.Signal(int, int)

    def __init__(self, width=50, height=68, parent=None):
        super().__init__(parent)
        self.pixels = validate_grid(np.full((height, width), 1, dtype=np.uint8))
        self.stitch = 0
        self.cell_size = 10.0
        self.origin = QtCore.QPointF()
        self._fit_view = True
        self._painting = False
        self._last_cell = None
        self._pan_position = None
        self._mouse_position = None
        self.setMouseTracking(True)
        self.setMinimumSize(360, 320)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setCursor(QtCore.Qt.CrossCursor)
        self._refresh_image()

    @property
    def grid_width(self):
        return self.pixels.shape[1]

    @property
    def grid_height(self):
        return self.pixels.shape[0]

    def _refresh_image(self):
        gray = np.ascontiguousarray(GRAYSCALE[self.pixels])
        self._image = QtGui.QImage(
            gray.data, self.grid_width, self.grid_height, gray.strides[0],
            QtGui.QImage.Format_Grayscale8,
        ).copy()

    def _changed(self):
        self._refresh_image()
        self.update()
        self.pattern_changed.emit()

    def set_pattern(self, pixels):
        self.pixels = validate_grid(pixels)
        self._painting = False
        self._last_cell = None
        self.fit_canvas()
        self._changed()

    def resize_grid(self, width, height):
        if not 1 <= width <= 1000 or not 1 <= height <= 1000:
            raise ValueError("Grid dimensions must be between 1 and 1000.")
        resized = np.full((height, width), 1, dtype=np.uint8)
        rows, cols = min(height, self.grid_height), min(width, self.grid_width)
        resized[:rows, :cols] = self.pixels[:rows, :cols]
        self.set_pattern(resized)

    def fit_canvas(self):
        self._fit_view = True
        self.cell_size = min(
            128.0,
            max(1, self.width() - 32) / self.grid_width,
            max(1, self.height() - 32) / self.grid_height,
        )
        self.origin = QtCore.QPointF(
            (self.width() - self.grid_width * self.cell_size) / 2,
            (self.height() - self.grid_height * self.cell_size) / 2,
        )
        self.update()
        self.update_mouse_position(self._mouse_position)

    def grid_position(self, position):
        return (position - self.origin) / self.cell_size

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
        self.origin = position - anchor * self.cell_size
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
        changed = False
        for col, row in clipped_cells(
            self._last_cell or cell, cell, self.grid_width, self.grid_height,
        ):
            if self.pixels[row, col] != self.stitch:
                self.pixels[row, col] = self.stitch
                changed = True
        self._last_cell = cell
        if changed:
            self._changed()

    def mousePressEvent(self, event):
        position = event_position(event)
        self.update_mouse_position(position)
        if event.button() == QtCore.Qt.MiddleButton:
            self._pan_position = position
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif event.button() == QtCore.Qt.LeftButton:
            self._painting = True
            self._last_cell = None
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
        elif self._painting and event.buttons() & QtCore.Qt.LeftButton:
            self.paint_to(position)
        self.update_mouse_position(position)
        event.accept()

    def mouseReleaseEvent(self, event):
        self.update_mouse_position(event_position(event))
        if event.button() == QtCore.Qt.MiddleButton:
            self._pan_position = None
            self.setCursor(QtCore.Qt.CrossCursor)
        elif event.button() == QtCore.Qt.LeftButton:
            if self._painting:
                self.paint_to(event_position(event))
            self._painting = False
            self._last_cell = None
        event.accept()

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
            self.grid_width * self.cell_size, self.grid_height * self.cell_size,
        )
        painter.drawImage(rect, self._image)
        painter.setPen(QtGui.QPen(QtGui.QColor("#6d747b"), 1))
        painter.drawRect(rect)
        if self.cell_size >= 8:
            painter.setPen(QtGui.QPen(QtGui.QColor(100, 110, 120, 90), 1))
            # Only draw grid lines that intersect the viewport.
            left = max(0, math.ceil(-self.origin.x() / self.cell_size))
            right = min(self.grid_width, math.floor((self.width() - self.origin.x()) / self.cell_size))
            top = max(0, math.ceil(-self.origin.y() / self.cell_size))
            bottom = min(self.grid_height, math.floor((self.height() - self.origin.y()) / self.cell_size))
            for col in range(left, right + 1):
                x = self.origin.x() + col * self.cell_size
                painter.drawLine(QtCore.QPointF(x, rect.top()), QtCore.QPointF(x, rect.bottom()))
            for row in range(top, bottom + 1):
                y = self.origin.y() + row * self.cell_size
                painter.drawLine(QtCore.QPointF(rect.left(), y), QtCore.QPointF(rect.right(), y))
