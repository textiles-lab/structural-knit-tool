"""A compact reference for the designer's existing gestures and shortcuts."""

from html import escape

from qtpy import QtGui, QtWidgets


def key_name(key):
    return QtGui.QKeySequence(key).toString(QtGui.QKeySequence.NativeText)


class ShortcutsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Shortcuts")
        self.resize(620, 640)
        layout = QtWidgets.QVBoxLayout(self)
        reference = QtWidgets.QTextBrowser()
        reference.setAccessibleName("Gestures and shortcuts")
        groups = (
            ("Canvas", (
                ("Right-drag or middle-drag", "Pan; keep selected items in place"),
                ("Scroll", "Zoom at the pointer"),
                ("Left-drag · Brush", "Paint stitches"),
                ("Left-click · Bucket", "Fill an area"),
                ("Fit Canvas button", "Fit the whole design in view"),
            )),
            ("Lines & guides", (
                ("Left-drag", "Draw a line, or move an existing one"),
                ("Drag an endpoint", "Adjust a single selected line"),
                ("Shift + left-drag", "Draw a new line over existing lines"),
                ("Ctrl + left-click", "Add or remove a line from the selection"),
                ("Shift + right-drag · Line", "Box-select enclosed line endpoints"),
                ("Ctrl + Shift + right-drag · Line", "Add boxed lines to the selection"),
            )),
            ("Select tool", (
                ("Left-drag", "Select a rectangle"),
                ("Drag inside the selection", "Preview moving selected pixels and lines"),
                ("Shift + left-drag", "Start a new selection"),
                ("Drag the round handle", "Rotate; hold Shift for 15° steps"),
                ("Apply button / Enter", "Commit a move, rotation, paste, or stamp"),
            )),
            ("Editing", (
                (key_name(QtGui.QKeySequence.Undo), "Undo"),
                (" / ".join(key_name(key) for key in ("Ctrl+Shift+Z", "Ctrl+Y")), "Redo"),
                (key_name(QtGui.QKeySequence.Copy), "Copy selected lines or a selected section"),
                (key_name(QtGui.QKeySequence.Paste), "Paste copied lines or preview a section"),
                ("Delete / Backspace", "Delete selected lines or erase a selected section"),
                ("Esc", "Cancel the current gesture or preview; clear a section selection"),
            )),
            ("Files", (
                (key_name(QtGui.QKeySequence.Open), "Open a JSON design"),
                (key_name(QtGui.QKeySequence.Save), "Save a JSON design"),
                (key_name("Ctrl+Shift+E"), "Export Knitout"),
            )),
        )
        sections = []
        for title, rows in groups:
            cells = "".join(
                f'<tr><td width="44%"><b>{escape(gesture)}</b></td>'
                f'<td>{escape(action)}</td></tr>'
                for gesture, action in rows
            )
            sections.append(
                f'<h3>{escape(title)}</h3><table width="100%" cellpadding="5">{cells}</table>'
            )
        reference.setHtml(
            "<h2>Gestures &amp; shortcuts</h2>"
            "<p>Use editing keys while the canvas has focus. "
            "Line and selection gestures use the matching tool.</p>"
            + "".join(sections)
        )
        layout.addWidget(reference)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
