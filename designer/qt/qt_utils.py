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


def color_button(name, color):
    color_base = QtGui.QColor(color)
    color_base.setAlpha(200)
    color_checked = QtGui.QColor(color)
    color_checked.setAlpha(250)
    button = QtWidgets.QPushButton()
    button.setToolTip(name)
    button.setAccessibleName(name)
    button.setCheckable(True)
    button.setStyleSheet(
        f"QPushButton {{ background: {color_base.name(QtGui.QColor.NameFormat.HexArgb)}; }}"
        f"QPushButton:checked {{ background: {color_checked.name(QtGui.QColor.NameFormat.HexArgb)}; }}"
    )
    return button


def add_button(layout, label, callback):
    button = QtWidgets.QPushButton(label)
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button
