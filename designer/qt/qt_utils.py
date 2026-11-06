# Shared Qt helpers for events, images, and widget setup.
from qtpy import QtCore, QtGui, QtWidgets


def event_position(event):
    return QtCore.QPointF(event.position() if hasattr(event, "position") else event.pos())


def rgba_image(rgba):
    # The NumPy array may go away after this function; the image must not borrow it.
    return QtGui.QImage(
        rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0],
        QtGui.QImage.Format_RGBA8888,
    ).copy()


def add_button(layout, label, callback):
    button = QtWidgets.QPushButton(label)
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button
