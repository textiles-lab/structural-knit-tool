# Design tool canvas logic and widget instatiation.
# I.e. "cell-based drawing tool manager" built on Qt.
# TODO: Consider using https://doc.qt.io/qt-6/qtcanvaspainter-index.html ?
# TODO: Add line wiring logic here? 

import math

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from .designer_state import DesignerStateTracker
from .pattern import GRAYSCALE


TOOLS = [
    ("Stitch", 0, "\U0001F58C"),
    ("Line", 1, "\U0001FBB0" ),
    # To be added:
    #("Bucket", 2, "\U0001FAA3"),
    # ("Selection", 3, "\U0001FBF0"),
    # ("Guides", 4, "\U0001F4CF")
]

def event_position(event):
    return QtCore.QPointF(event.position() if hasattr(event, "position") else event.pos())


class PatternCanvas(QtWidgets.QWidget):
    pattern_changed = QtCore.Signal()
    grid_position_changed = QtCore.Signal(int, int)

    def __init__(self, width=50, height=50, parent=None, *, stitch_ratio=1.0):
        super().__init__(parent)
        stitch_ratio = self._validate_stitch_ratio(stitch_ratio)
        self.state = DesignerStateTracker(height=height, width=width)
        self.stitch = 0
        self.selected_tool = TOOLS[0][1] # Default 'Stitch'
        self._stitch_ratio = stitch_ratio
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

    # Indexable properties: i.e. canvas.pixel; canvas.grid_width... 
    @property
    def pixels(self):
        return self.state.active_pattern

    @property
    def grid_width(self):
        return self.state.width

    @property
    def grid_height(self):
        return self.state.height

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
        self.fit_canvas()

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
        self.state.set_pattern(pixels)
        self._painting = False
        self._last_cell = None
        self.fit_canvas()
        self._changed()

    def resize_grid(self, width, height):
        self.state.resize(height=height, width=width)
        self._painting = False
        self._last_cell = None
        self.fit_canvas()
        self._changed()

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
            self.grid_width * self.cell_width, self.grid_height * self.cell_height,
        )
        painter.drawImage(rect, self._image)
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
