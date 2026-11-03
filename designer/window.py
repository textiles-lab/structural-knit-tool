# UI home, this is where the buttons, and general non-drawing canvas elements live! 
from pathlib import Path

from qtpy import QtCore, QtWidgets, QtGui

from .canvas import PatternCanvas, TOOLS
from .pattern import MAX_DIMENSION, STITCHES, open_pattern, save_knitout, save_pattern

class DesignerWindow(QtWidgets.QMainWindow):
    def __init__(self, width=50, height=50, stitch_ratio=1.0, pattern_path=None):
        super().__init__()
        self.setWindowTitle("Structural Knit Designer")
        self.resize(1000, 800)
        self.simulations = [] # Simulation instances
        self.pattern_path = None
        self.canvas = PatternCanvas(width, height, stitch_ratio=stitch_ratio)
        self._file_menu()
        self._simulation_action()
        
        # Side panel
        panel = QtWidgets.QWidget()
        controls = QtWidgets.QVBoxLayout(panel)
        controls.setContentsMargins(12, 12, 12, 12)
        self._dimension_controls(controls, width, height)
        self._tool_selection(controls)
        self._stitch_color_buttons(controls)
        self._action_buttons(controls)
        controls.addStretch()
        self._help_hint(controls)
        panel.setFixedWidth(max(215, controls.minimumSize().width()))

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        layout.addWidget(self.canvas, 1)
        self.setCentralWidget(central)
        self._mouse_position_widget() # small textbox showing  mouse position
        self.canvas.pattern_changed.connect(self.update_status) # reinstatiate canvas
        if pattern_path:
            self.load_pattern(pattern_path) # load default pattern
        self.update_status()

    # --- UI OBJECT INSTATIATION ---
    def _file_menu(self):
        menu_bar = self.menuBar()
        menu_bar.setNativeMenuBar(False)
        file_menu = menu_bar.addMenu("&File")
        for label, callback, shortcut in (
            ("Open PNG…", self.open_png, QtGui.QKeySequence.StandardKey.Open),
            ("Save PNG…", self.save_png, QtGui.QKeySequence.StandardKey.Save),
            ("Export Knitout…", self.export_knitout, "Ctrl+Shift+E"),
        ):
            action = QtGui.QAction(label, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            file_menu.addAction(action)

    def _simulation_action(self):
        self.sim_action = QtGui.QAction("Simulate", self)
        self.sim_action.triggered.connect(self.run_simulator)
        self.menuBar().addAction(self.sim_action)
    
    def _tool_selection(self, controls):
        controls.addWidget(QtWidgets.QLabel("Tool Selection"))
        self.tool_group = QtWidgets.QButtonGroup(self)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        controls.addLayout(buttons)

        for name, value, display_character in TOOLS:
            button = QtWidgets.QPushButton(display_character)
            button.setFixedHeight(30)
            button.setToolTip(name)
            button.setCheckable(True)
            button.setChecked(value == self.canvas.selected_tool)
            self.tool_group.addButton(button, value)
            buttons.addWidget(button, 1)
        self.tool_group.idClicked.connect(self.select_tool)


    def _stitch_color_buttons(self, controls):
        controls.addWidget(QtWidgets.QLabel("Stitch Selection"))
        self.stitch_group = QtWidgets.QButtonGroup(self)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        controls.addLayout(buttons)

        # Makes buttons for stitch selection
        for name, value, color in STITCHES:
            # Preview pixel colors
            color_base = QtGui.QColor(color)
            color_base.setAlpha(200)
            color_hover = QtGui.QColor(color)
            color_hover.setAlpha(250)

            button = QtWidgets.QPushButton()
            button.setToolTip(name)
            button.setCheckable(True)
            button.setChecked(value == self.canvas.stitch)
            button.setStyleSheet(
                """QPushButton {
                    padding: 8px;
                    text-align: left;
                    border-left: 12px solid;
                    background: """
                    + color_base.name(QtGui.QColor.NameFormat.HexArgb) +
                 """;
                }
                QPushButton:checked {
                    font-weight: bold;
                    background: """
                    + color_hover.name(QtGui.QColor.NameFormat.HexArgb) + ';}'
            )
            self.stitch_group.addButton(button, value)
            buttons.addWidget(button, 1)
        self.stitch_group.idClicked.connect(self.select_stitch)

    def _dimension_controls(self, controls, width, height):
        toggle = QtWidgets.QToolButton()
        toggle.setText("Design Dimensions")
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        toggle.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        controls.addWidget(toggle)

        properties = QtWidgets.QWidget()
        properties_controls = QtWidgets.QVBoxLayout(properties)
        properties_controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(properties)

        def set_expanded(expanded):
            properties.setVisible(expanded)
            toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)

        toggle.toggled.connect(set_expanded)

        dimensions = QtWidgets.QFormLayout()
        self.width_spin = QtWidgets.QSpinBox()
        self.height_spin = QtWidgets.QSpinBox()
        for spin, value in ((self.width_spin, width), (self.height_spin, height)):
            spin.setRange(1, MAX_DIMENSION)
            spin.setValue(value)
        dimensions.addRow("Width", self.width_spin)
        dimensions.addRow("Height", self.height_spin)

        self.stitch_ratio_spin = QtWidgets.QDoubleSpinBox()
        self.stitch_ratio_spin.setDecimals(2)
        self.stitch_ratio_spin.setRange(0.01, 3.0)
        self.stitch_ratio_spin.setSingleStep(0.05)
        self.stitch_ratio_spin.setValue(self.canvas.stitch_ratio)
        self.stitch_ratio_spin.setAccessibleName("Stitch width / height ratio")
        self.stitch_ratio_spin.setToolTip(
           "Display width / height. Changes apply immediately."
        )
        self.stitch_ratio_spin.valueChanged.connect(self.canvas.set_stitch_ratio)
        dimensions.addRow("Stitch ratio", self.stitch_ratio_spin)
        properties_controls.addLayout(dimensions)
        self._button(properties_controls, "Resize", self.resize_pattern)
        toggle.setChecked(True)

    def _action_buttons(self, controls):
        controls.addSpacing(12)
        self._button(controls, "Fit Canvas", self.canvas.fit_canvas)

    def _help_hint(self, controls):
        hint = QtWidgets.QLabel(
            "Left drag: draw\nWheel: zoom\nMiddle drag: pan\n\n"
            #"Resize hides cells outside the\nnew size. Grow again to restore them."
        )
        hint.setWordWrap(True)
        controls.addWidget(hint)

    def _mouse_position_widget(self):
        self.mouse_position_box = QtWidgets.QLineEdit("X: —    Y: —")
        self.mouse_position_box.setReadOnly(True)
        self.mouse_position_box.setFixedWidth(75)
        self.mouse_position_box.setAccessibleName("Mouse position in grid")
        self.mouse_position_box.setToolTip("Zero-based grid coordinates, measured from the top-left cell.")
        self.statusBar().addPermanentWidget(self.mouse_position_box)
        self.canvas.grid_position_changed.connect(self.update_mouse_position)

    def _button(self, layout, label, callback):
        button = QtWidgets.QPushButton(label)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button


    # --- INTERACTION FUNCTIONS ---
    def select_tool(self, value):
        self.canvas.selected_tool = value
        self.update_status()

    def select_stitch(self, value):
        self.canvas.stitch = value
        self.update_status()

    def update_status(self):
        name = STITCHES[self.canvas.stitch][0]
        self.statusBar().showMessage(
            f"{self.canvas.grid_width} columns × {self.canvas.grid_height} rows · {name}"
        )

    def update_mouse_position(self, col, row):
        text = f"({col}, {row})" if col >= 0 and row >= 0 else "(-, -)"
        self.mouse_position_box.setText(text)

    def resize_pattern(self):
        self.canvas.resize_grid(self.width_spin.value(), self.height_spin.value())

    def load_pattern(self, path):
        self.canvas.set_pattern(open_pattern(path))
        self.pattern_path = Path(path)
        self.width_spin.setValue(self.canvas.grid_width)
        self.height_spin.setValue(self.canvas.grid_height)

    def open_png(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open pattern", str(self.pattern_path or ""), "PNG images (*.png)"
        )
        if path:
            try:
                self.load_pattern(path)
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(self, "Could not open pattern", str(error))

    def _output_path(self, title, suffix, file_filter):
        default = self.pattern_path.with_suffix(suffix) if self.pattern_path else Path("pattern" + suffix)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, str(default), file_filter)
        if path and not Path(path).suffix:
            path += suffix
        return path

    def save_png(self):
        path = self._output_path("Save pattern PNG", ".png", "PNG images (*.png)")
        if path:
            try:
                save_pattern(path, self.canvas.pixels)
                self.pattern_path = Path(path)
                self.statusBar().showMessage(f"Saved {path}")
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(self, "Could not save pattern", str(error))

    def export_knitout(self):
        path = self._output_path("Save knitout", ".k", "Knitout files (*.k)")
        if path:
            try:
                save_knitout(path, self.canvas.pixels.copy())
                self.statusBar().showMessage(f"Saved {path}")
            except Exception as error:
                QtWidgets.QMessageBox.critical(self, "Could not save knitout", str(error))

    def run_simulator(self):
        from .simulation import create_snapshot

        viewer = None
        self.sim_action.setEnabled(False)
        self.statusBar().showMessage("Preparing simulator snapshot…")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            viewer = create_snapshot(self.canvas.pixels.copy())
            viewer.plotter.app_window.signal_close.connect(lambda: self._forget_simulation(viewer))
            self.simulations.append(viewer)
            viewer.show(start_event_loop=False)
            self.statusBar().showMessage("Simulator opened with a snapshot of the current pattern.")
        except Exception as error:
            if viewer is not None:
                viewer.close()
                viewer.plotter.close()
                self._forget_simulation(viewer)
            QtWidgets.QMessageBox.critical(self, "Could not run simulator", str(error))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.sim_action.setEnabled(True)

    def _forget_simulation(self, viewer):
        if viewer in self.simulations:
            # Helps avoid finickyness from python processes....
            self.simulations.remove(viewer)

    def closeEvent(self, event):
        for viewer in list(self.simulations):
            viewer.close()
            viewer.plotter.close()
        self.simulations.clear()
        super().closeEvent(event)
