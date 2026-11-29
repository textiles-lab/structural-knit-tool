# UI home, this is where the buttons, and general non-drawing canvas elements live!
from pathlib import Path

from qtpy import QtCore, QtWidgets, QtGui

from .components.io import (
    load_design,
    open_layer_png,
    open_pattern,
    save_design,
    save_knitout,
    save_layer_png,
)
from .components.designer_state import DesignerStateTracker
from .components.layer.constants import LAYERS, LAYER_LABELS
from .components.line.constants import LINE_STITCHES
from .components.pattern.constants import STITCHES
from .components.tool.constants import TOOLS
from .components.tool.tool_type import ToolType
from .constants import MAX_DIMENSION
from .qt.canvas import PatternCanvas
from .qt.shortcuts import ShortcutsDialog
from .qt.qt_utils import add_button, collapsible_section, color_button


class DesignerWindow(QtWidgets.QMainWindow):
    def __init__(self, width=50, height=50, stitch_ratio=1.0, pattern_path=None):
        super().__init__()
        self.setWindowTitle("Structural Knit Designer")
        self.resize(1000, 800)
        self.simulations = []  # Simulation instances
        self.simulation_config = None
        self.simulation_config_path = None
        self.pattern_path = None
        self.design_path = None
        self._png_paths = {}
        self._paint_color = (0, 0, 0, 255)
        self.canvas = PatternCanvas(width, height, stitch_ratio=stitch_ratio)
        self._file_menu()
        self._edit_menu()
        self._simulation_menu()
        self._help_menu()

        # Side panel
        self.side_panel = QtWidgets.QWidget()
        controls = QtWidgets.QVBoxLayout(self.side_panel)
        controls.setContentsMargins(8, 12, 8, 12)
        self._undo_redo(controls)
        self._dimension_controls(controls, width, height)
        self._tool_selection(controls)
        self._section_controls(controls)
        self._clear_fit(controls)
        controls.addStretch()
        self.side_panel.setFixedWidth(max(215, controls.minimumSize().width()))

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.side_panel)
        canvas_area = QtWidgets.QWidget()
        canvas_layout = QtWidgets.QVBoxLayout(canvas_area)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        layer_panel = QtWidgets.QFrame()
        layer_panel.setFrameShape(QtWidgets.QFrame.StyledPanel)
        layer_layout = QtWidgets.QHBoxLayout(layer_panel)
        self.side_panel_toggle = QtWidgets.QToolButton()
        self.side_panel_toggle.setCheckable(True)
        self.side_panel_toggle.setChecked(True)
        self.side_panel_toggle.toggled.connect(self.set_side_panel_visible)
        self.set_side_panel_visible(True)
        layer_layout.addWidget(self.side_panel_toggle)
        layer_layout.addWidget(QtWidgets.QLabel("Layers"))
        self.layer_tabs = QtWidgets.QTabBar()
        self.layer_tabs.setAccessibleName("Design layers")
        self.layer_tabs.setExpanding(False)
        for name in LAYER_LABELS:
            self.layer_tabs.addTab(name)
        self.layer_tabs.currentChanged.connect(
            lambda index: self.canvas.set_active_layer(LAYERS[index])
        )
        layer_layout.addWidget(self.layer_tabs)
        layer_layout.addStretch()
        canvas_layout.addWidget(layer_panel)
        canvas_layout.addWidget(self.canvas, 1)
        layout.addWidget(canvas_area, 1)
        self.setCentralWidget(central)
        self._mouse_position_widget()  # small textbox showing  mouse position
        self.canvas.pattern_changed.connect(self.update_status)  # reinstatiate canvas
        self.canvas.line_selection_changed.connect(self.update_status)
        self.canvas.layer_changed.connect(self.update_status)
        self.canvas.pattern_changed.connect(self.update_stroke_size_controls)
        self.canvas.dimensions_changed.connect(self._sync_dimensions)
        self.canvas.history_changed.connect(self.update_undo)
        self.canvas.section_changed.connect(self.update_status)
        if pattern_path:
            self.load_pattern(pattern_path)  # load default pattern
        self.update_status()
        self.update_undo()

    # --- UI SETUP ---
    def _file_menu(self):
        menu_bar = self.menuBar()
        menu_bar.setNativeMenuBar(False)
        file_menu = menu_bar.addMenu("&File")
        for label, callback, shortcut in (
            (
                "Open design as JSON…",
                self.open_json,
                QtGui.QKeySequence.StandardKey.Open,
            ),
            ("Open design as PNG…", self.open_pattern_png, QtGui.QKeySequence()),
            (
                "Export design as JSON…",
                self.save_json,
                QtGui.QKeySequence.StandardKey.Save,
            ),
        ):
            action = QtGui.QAction(label, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            file_menu.addAction(action)
        file_menu.addSeparator()
        for title, callback in (
            ("Import PNG", self.import_png),
            ("Export PNG", self.export_png),
        ):
            submenu = file_menu.addMenu(title)
            for layer, label in zip(LAYERS, ("Pattern", "Shape", "Colors")):
                action = submenu.addAction(label + "…")
                action.triggered.connect(
                    lambda checked=False, name=layer, handler=callback: handler(name)
                )
        file_menu.addSeparator()
        carrier_menu = file_menu.addMenu("Knitout carriers")
        self.knitout_carriers = QtGui.QActionGroup(self)
        self.knitout_carriers.setExclusive(True)
        for count, label in ((1, "Single carrier"), (2, "Two carriers")):
            action = carrier_menu.addAction(label)
            action.setCheckable(True)
            action.setData(count)
            self.knitout_carriers.addAction(action)
            action.setChecked(count == 1)
        self.skip_bindoff_action = file_menu.addAction("Skip bindoff")
        self.skip_bindoff_action.setCheckable(True)
        self.skip_bindoff_action.setToolTip(
            "Drop active stitches instead of binding off when exporting Knitout."
        )
        action = file_menu.addAction("Export Knitout…")
        action.setShortcut("Ctrl+Shift+E")
        action.triggered.connect(self.export_knitout)

    def _simulation_menu(self):
        menu = self.menuBar().addMenu("&Simulate")
        action = menu.addAction("Load config…")
        action.triggered.connect(self.load_simulation_config)
        self.sim_action = menu.addAction("Run simulation")
        self.sim_action.triggered.connect(self.run_simulator)

    def _edit_menu(self):
        menu = self.menuBar().addMenu("&Edit")
        self.undo_action = menu.addAction("Undo")
        self.undo_action.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self.undo_action.setEnabled(False)
        self.undo_action.triggered.connect(self.canvas.undo)
        self.redo_action = menu.addAction("Redo")
        self.redo_action.setShortcuts(
            [QtGui.QKeySequence("Ctrl+Shift+Z"), QtGui.QKeySequence("Ctrl+Y")]
        )
        self.redo_action.setEnabled(False)
        self.redo_action.triggered.connect(self.canvas.redo)

    def _help_menu(self):
        self._shortcuts_dialog = None
        self.help_button = QtWidgets.QToolButton()
        self.help_button.setText("Help")
        self.help_button.setAccessibleName("Help")
        self.help_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.help_button)
        menu.addAction("Shortcuts", self.show_shortcuts)
        self.help_button.setMenu(menu)
        self.menuBar().setCornerWidget(self.help_button, QtCore.Qt.TopRightCorner)

    def show_shortcuts(self):
        if self._shortcuts_dialog is None:
            self._shortcuts_dialog = ShortcutsDialog(self)
        self._shortcuts_dialog.show()
        self._shortcuts_dialog.raise_()
        self._shortcuts_dialog.activateWindow()

    def _tool_selection(self, controls):
        controls = collapsible_section(controls, "Tool Selection", expanded=True)
        self.tool_group = QtWidgets.QButtonGroup(self)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(4)
        controls.addLayout(buttons)

        for name, value, icon_path in TOOLS:
            button = QtWidgets.QPushButton()
            button.setIcon(QtGui.QIcon(str(icon_path)))
            button.setIconSize(QtCore.QSize(20, 20))
            button.setFixedSize(32, 30)
            button.setAccessibleName(name)
            button.setToolTip(
                "Line: drag to draw or move. Shift-drag draws over existing lines.\n"
                "Ctrl-click selects multiple lines; Shift+right-drag box-selects enclosed endpoints.\n"
                "Ctrl+C / Ctrl+V copy and paste within this layer. Delete / Backspace deletes."
                if value == ToolType.LINE
                else (
                    "Guide: drag to draw or move a guide, including outside the grid.\n"
                    "Shift-drag draws a new guide; Ctrl-click selects multiple guides.\n"
                    "Delete removes selected guides. Guides belong to this layer and never affect output."
                    if value == ToolType.GUIDE
                    else (
                        "Select: drag a rectangle; drag inside it to move its pixels and enclosed lines.\n"
                        "Drag the knob above the selection to rotate; Shift snaps rotation to 15 degrees.\n"
                        "Ctrl+C copies, Ctrl+V previews a paste, Delete erases. Shift-drag starts a new selection.\n"
                        "Moves, rotations, pastes, and stamps stay previews. Apply / Enter commits; Escape cancels."
                        if value == ToolType.SELECT
                        else name
                    )
                )
            )
            button.setCheckable(True)
            button.setChecked(value == self.canvas.selected_tool)
            self.tool_group.addButton(button, value)
            buttons.addWidget(button, 1)
        self.tool_group.idClicked.connect(self.select_tool)
        self.guides_toggle_button = add_button(
            controls,
            "Hide guides",
            lambda: self.canvas.set_guides_visible(not self.canvas.guides_visible),
        )
        self.clear_guides_button = add_button(
            controls, "Clear guides", self.canvas.clear_guides
        )

        stroke_size = QtWidgets.QFormLayout()
        self.stroke_width_spin = QtWidgets.QSpinBox()
        self.stroke_height_spin = QtWidgets.QSpinBox()
        for spin, label, value in (
            (
                self.stroke_width_spin,
                "Stroke width (columns)",
                self.canvas.stitch_width,
            ),
            (
                self.stroke_height_spin,
                "Stroke height (rows)",
                self.canvas.stitch_height,
            ),
        ):
            spin.setRange(1, MAX_DIMENSION)
            spin.setValue(value)
            spin.setAccessibleName(label)
            spin.setToolTip(
                "Resize the selected lines and set the footprint for new Brush and Line strokes in this layer."
            )
            spin.valueChanged.connect(self.change_stroke_size)
            stroke_size.addRow(label.removeprefix("Stroke ").capitalize(), spin)
        controls.addLayout(stroke_size)
        self.canvas.line_selection_changed.connect(self.update_stroke_size_controls)

        self.send_back_button = add_button(
            controls, "Send to back", self.canvas.send_selected_lines_to_back
        )
        self.send_back_button.setToolTip(
            "Place selected lines behind the other lines in this layer."
        )
        line_actions = QtWidgets.QVBoxLayout()
        controls.addLayout(line_actions)
        self.flatten_button = add_button(
            line_actions, "Flatten lines", self.canvas.flatten_active_lines
        )
        self.flatten_button.setToolTip(
            "Merge the active layer's lines into its pixels and discard their geometry."
        )
        self.flatten_button.setEnabled(False)
        self.resize_selection_button = add_button(
            line_actions, "Resize to selection", self.canvas.resize_to_selection
        )
        self.resize_selection_button.setToolTip(
            "Crop all layers to the selected rectangle, moving its top-left to (0, 0)."
        )
        self._layer_value_controls(controls)

    def _stitch_color_buttons(self, controls):
        controls.addWidget(QtWidgets.QLabel("Stitch Selection"))
        self.stitch_group = QtWidgets.QButtonGroup(self)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        controls.addLayout(buttons)

        for name, value, color in STITCHES + LINE_STITCHES:
            button = color_button(name, color)
            button.setChecked(value == self.canvas.stitch)
            self.stitch_group.addButton(button, value)
            buttons.addWidget(button, 1)
        self.stitch_group.idClicked.connect(self.select_stitch)

    def _layer_value_controls(self, controls):
        self.layer_value_stack = QtWidgets.QStackedWidget()
        self.layer_value_stack.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum
        )
        controls.addWidget(self.layer_value_stack)
        for layer in LAYERS:
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setAlignment(QtCore.Qt.AlignTop)
            self.layer_value_stack.addWidget(page)
            if layer == "pattern":
                self._stitch_color_buttons(layout)
            elif layer == "shape":
                layout.addWidget(QtWidgets.QLabel("Shaping"))
                self.shape_group = QtWidgets.QButtonGroup(self)
                row = QtWidgets.QHBoxLayout()
                row.setSpacing(6)
                layout.addLayout(row)
                for text, value in (("Include", 1), ("Exclude", 0)):
                    button = color_button(text, "#000000" if value else "#ffffff")
                    self.shape_group.addButton(button, value)
                    row.addWidget(button, 1)
                self.shape_group.idClicked.connect(
                    lambda value: self.canvas.set_drawing_value(bool(value))
                )
            else:
                layout.addWidget(QtWidgets.QLabel("Color"))
                self.color_group = QtWidgets.QButtonGroup(self)
                self.color_button = add_button(
                    layout, "Choose color…", self.choose_color
                )
                self.erase_color_button = add_button(
                    layout, "Transparent eraser", self.erase_color
                )
                for button, value in (
                    (self.color_button, 0),
                    (self.erase_color_button, 1),
                ):
                    button.setCheckable(True)
                    button.setStyleSheet(
                        "QPushButton:checked { border: 2px solid #0078d4; padding: 3px; }"
                    )
                    self.color_group.addButton(button, value)

    def choose_color(self):
        value = (
            self.canvas.selected_line.value
            if self.canvas.selected_line
            else self.canvas.drawing_value
        )
        initial = value if value[3] else self._paint_color
        color = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(*initial), self, "Choose layer color"
        )
        if color.isValid():
            self._paint_color = (*color.getRgb()[:3], 255)
            self.canvas.set_drawing_value(self._paint_color)
        self.update_status()

    def erase_color(self):
        self.canvas.set_drawing_value((0, 0, 0, 0))

    def _dimension_controls(self, controls, width, height):
        properties_controls = collapsible_section(controls, "Design Dimensions")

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
        add_button(properties_controls, "Resize", self.resize_pattern)

    def _section_controls(self, controls):
        self.section_controls = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.section_controls)
        layout.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.section_controls)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.copy_section_button = add_button(row, "Copy", self.canvas.copy_section)
        self.paste_section_button = add_button(row, "Paste", self.canvas.paste_section)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.stamp_section_button = add_button(row, "Stamp", self.canvas.stamp_section)
        self.erase_section_button = add_button(
            row, "Erase", self.canvas.erase_selected_section
        )
        repeat_layout = QtWidgets.QFormLayout()
        layout.addLayout(repeat_layout)
        self.repeat_x_spin = QtWidgets.QSpinBox()
        self.repeat_y_spin = QtWidgets.QSpinBox()
        for label, spin in (
            ("X repeats", self.repeat_x_spin),
            ("Y repeats", self.repeat_y_spin),
        ):
            spin.setRange(1, MAX_DIMENSION)
            spin.setValue(1)
            spin.setAccessibleName(label)
            spin.setToolTip(
                "Total tile count, including the first copy. Preview updates immediately; Apply commits it."
            )
            spin.valueChanged.connect(
                lambda: self.canvas.set_section_repeats(
                    self.repeat_x_spin.value(),
                    self.repeat_y_spin.value(),
                )
            )
            repeat_layout.addRow(label, spin)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.apply_section_button = add_button(row, "Apply", self.canvas.apply_section)
        self.cancel_section_button = add_button(
            row, "Cancel", lambda: self.canvas.cancel_gesture()
        )

    def _undo_redo(self, controls):
        controls.addSpacing(12)
        history_row = QtWidgets.QHBoxLayout()
        controls.addLayout(history_row)
        self.undo_button = add_button(history_row, "Undo", self.canvas.undo)
        self.redo_button = add_button(history_row, "Redo", self.canvas.redo)
        self.undo_button.setToolTip(
            "Undo the last design edit (Ctrl+Z). Keeps up to five actions in this session."
        )

    def _clear_fit(self, controls):
        clear_button = add_button(
            controls, "Clear layer", self.canvas.clear_active_layer
        )
        clear_button.setToolTip(
            "Reset the current layer's pixels, lines, and guides, including hidden data."
        )
        add_button(controls, "Fit Canvas", self.canvas.fit_canvas)

    def _mouse_position_widget(self):
        self.mouse_position_box = QtWidgets.QLineEdit("X: —    Y: —")
        self.mouse_position_box.setReadOnly(True)
        self.mouse_position_box.setFixedWidth(75)
        self.mouse_position_box.setAccessibleName("Mouse position in grid")
        self.mouse_position_box.setToolTip(
            "Zero-based grid coordinates, measured from the top-left cell."
        )
        self.statusBar().addPermanentWidget(self.mouse_position_box)
        self.canvas.grid_position_changed.connect(self.update_mouse_position)

    # --- INTERACTION FUNCTIONS ---
    def set_side_panel_visible(self, visible):
        self.side_panel.setVisible(visible)
        self.side_panel_toggle.setArrowType(
            QtCore.Qt.LeftArrow if visible else QtCore.Qt.RightArrow
        )
        label = "Hide side panel" if visible else "Show side panel"
        self.side_panel_toggle.setToolTip(label)
        self.side_panel_toggle.setAccessibleName(label)

    def select_tool(self, value):
        self.canvas.selected_tool = value
        self.update_status()

    def select_stitch(self, value):
        if (
            value in (item[1] for item in LINE_STITCHES)
            and self.canvas.selected_tool != ToolType.LINE
        ):
            return
        self.canvas.set_stitch(value)
        self.update_status()

    def change_stroke_size(self):
        self.canvas.set_stitch_size(
            self.stroke_width_spin.value(), self.stroke_height_spin.value()
        )

    def update_stroke_size_controls(self):
        line = self.canvas.selected_line
        width, height = (
            (line.width, line.height)
            if line is not None
            else (self.canvas.stitch_width, self.canvas.stitch_height)
        )
        with QtCore.QSignalBlocker(self.stroke_width_spin), QtCore.QSignalBlocker(
            self.stroke_height_spin
        ):
            self.stroke_width_spin.setValue(width)
            self.stroke_height_spin.setValue(height)

    def update_status(self):
        layer = self.canvas.active_layer
        guide_tool = self.canvas.selected_tool == ToolType.GUIDE
        select_tool = self.canvas.selected_tool == ToolType.SELECT
        self.send_back_button.setVisible(self.canvas.selected_tool == ToolType.LINE)
        self.send_back_button.setEnabled(bool(self.canvas.selected_lines))
        self.flatten_button.setEnabled(
            bool(self.canvas.active_layer_data.lines)
            and not (guide_tool or select_tool)
        )
        self.clear_guides_button.setEnabled(bool(self.canvas.active_layer_data.guides))
        self.clear_guides_button.setVisible(guide_tool)
        self.guides_toggle_button.setVisible(guide_tool)
        self.guides_toggle_button.setText(
            "Hide guides" if self.canvas.guides_visible else "Show guides"
        )
        self.section_controls.setVisible(select_tool)
        placing = self.canvas.placing_section
        has_section = self.canvas.section_rectangle is not None and not placing
        self.resize_selection_button.setVisible(select_tool)
        self.resize_selection_button.setEnabled(has_section)
        self.copy_section_button.setEnabled(has_section)
        self.paste_section_button.setEnabled(
            self.canvas.can_paste_section and not placing
        )
        self.stamp_section_button.setEnabled(has_section)
        self.erase_section_button.setEnabled(has_section)
        self.apply_section_button.setVisible(placing)
        self.cancel_section_button.setVisible(placing)
        self.stroke_width_spin.setEnabled(not (guide_tool or select_tool))
        self.stroke_height_spin.setEnabled(not (guide_tool or select_tool))
        self.layer_value_stack.setVisible(not (guide_tool or select_tool))
        index = LAYERS.index(layer)
        with QtCore.QSignalBlocker(self.layer_tabs):
            self.layer_tabs.setCurrentIndex(index)
        self.layer_value_stack.setCurrentIndex(index)
        self.tool_group.button(self.canvas.selected_tool).setChecked(True)
        for _, value, _ in LINE_STITCHES:
            self.stitch_group.button(value).setVisible(
                self.canvas.selected_tool == ToolType.LINE
            )
        line = self.canvas.selected_line if not guide_tool else None
        value = line.value if line is not None else self.canvas.drawing_value
        if layer == "pattern":
            self.stitch_group.button(value).setChecked(True)
            name = (STITCHES + LINE_STITCHES)[value][0]
        elif layer == "shape":
            self.shape_group.button(int(value)).setChecked(True)
            name = "Include" if value else "Exclude"
        else:
            self.color_group.button(0 if value[3] else 1).setChecked(True)
            name = QtGui.QColor(*value).name() if value[3] else "Transparent eraser"
            swatch = QtGui.QColor(*(value if value[3] else self._paint_color)).name()
            self.color_button.setStyleSheet(
                f"QPushButton {{ border-left: 12px solid {swatch}; }}"
                "QPushButton:checked { border: 2px solid #0078d4; padding: 3px;"
                f" border-left: 12px solid {swatch}; }}"
            )
        layer_name = LAYER_LABELS[index]
        if guide_tool:
            name = "Guide"
        elif select_tool:
            name = "Select"
        self.statusBar().showMessage(
            f"{self.canvas.grid_width} columns × {self.canvas.grid_height} rows · {layer_name} · {name}"
        )

    def update_undo(self):
        self.undo_action.setEnabled(self.canvas.can_undo)
        self.undo_button.setEnabled(self.canvas.can_undo)
        self.redo_action.setEnabled(self.canvas.can_redo)
        self.redo_button.setEnabled(self.canvas.can_redo)

    def update_mouse_position(self, col, row):
        text = f"({col}, {row})" if col >= 0 and row >= 0 else "(-, -)"
        self.mouse_position_box.setText(text)

    def resize_pattern(self):
        self.canvas.resize_grid(self.width_spin.value(), self.height_spin.value())

    def load_pattern(self, path):
        # Opening a document replaces all layers and adopts the file's dimensions.
        if Path(path).suffix.lower() == ".json":
            self.canvas.set_design(load_design(path))
            self.design_path = Path(path)
        else:
            pixels = open_pattern(path)
            state = DesignerStateTracker(height=pixels.shape[0], width=pixels.shape[1])
            state.set_layer_pixels("pattern", pixels)
            self.canvas.set_design(state)
            self.design_path = None
        self._png_paths.clear()
        self.pattern_path = Path(path)
        self._sync_dimensions()

    def _sync_dimensions(self):
        self.width_spin.setValue(self.canvas.grid_width)
        self.height_spin.setValue(self.canvas.grid_height)

    def open_json(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open design JSON",
            str(self.design_path or ""),
            "JSON designs (*.json)",
        )
        if path:
            try:
                self.canvas.set_design(load_design(path))
                self.design_path = Path(path)
                self.pattern_path = Path(path)
                self._png_paths.clear()
                self._sync_dimensions()
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(
                    self, "Could not open design", str(error)
                )

    def open_pattern_png(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open pattern PNG",
            str(self.pattern_path or self.design_path or ""),
            "PNG images (*.png)",
        )
        if path:
            try:
                self.load_pattern(path)
                self.canvas.set_active_layer("pattern")
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(
                    self, "Could not open pattern PNG", str(error)
                )

    def _output_path(self, title, suffix, file_filter, *, default=None):
        if default is None:
            source = self.design_path or self.pattern_path
            default = source.with_suffix(suffix) if source else Path("pattern" + suffix)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, str(default), file_filter
        )
        if path and not Path(path).suffix:
            path += suffix
        return path

    def save_json(self):
        path = self._output_path("Save design JSON", ".json", "JSON designs (*.json)")
        if path:
            try:
                save_design(path, self.canvas.state)
                self.design_path = Path(path)
                self.statusBar().showMessage(f"Saved {path}")
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(
                    self, "Could not save design", str(error)
                )

    def import_png(self, layer):
        initial = (
            self._png_paths.get(layer) or self.design_path or self.pattern_path or ""
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Import {layer} PNG", str(initial), "PNG images (*.png)"
        )
        if path:
            try:
                self.canvas.set_layer_pixels(layer, open_layer_png(path, layer))
                self._png_paths[layer] = Path(path)
                self._sync_dimensions()
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(self, "Could not import PNG", str(error))

    def export_png(self, layer):
        source = self.design_path or self.pattern_path or Path("pattern.json")
        default = source.with_name(f"{source.stem}_{layer}.png")
        path = self._output_path(
            f"Export {layer} PNG",
            ".png",
            "PNG images (*.png)",
            default=default,
        )
        if path:
            try:
                save_layer_png(path, layer, self.canvas.state.composite_layer(layer))
                self.statusBar().showMessage(f"Saved {path}")
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(self, "Could not export PNG", str(error))

    def export_knitout(self):
        path = self._output_path("Save knitout", ".k", "Knitout files (*.k)")
        if path:
            try:
                state = self.canvas.state
                save_knitout(
                    path,
                    state.composite_pattern(),
                    shape_mask=state.composite_shape(),
                    carrier_count=self.knitout_carriers.checkedAction().data(),
                    skip_bind_off=self.skip_bindoff_action.isChecked(),
                )
                self.statusBar().showMessage(f"Saved {path}")
            except ValueError as error:
                QtWidgets.QMessageBox.warning(
                    self, "Could not export knitout", str(error)
                )
            except Exception as error:
                QtWidgets.QMessageBox.critical(
                    self, "Could not save knitout", str(error)
                )

    def load_simulation_config(self):
        from .simulation import CONFIG_PATH, load_config

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load simulation config",
            str(self.simulation_config_path or CONFIG_PATH),
            "JSON config (*.json)",
        )
        if path:
            try:
                config = load_config(path)
                self.simulation_config = config
                self.simulation_config_path = Path(path)
                self.statusBar().showMessage(f"Loaded simulation config: {path}")
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.critical(
                    self, "Could not load simulation config", str(error)
                )

    def run_simulator(self):
        from .simulation import create_snapshot

        viewer = None
        self.sim_action.setEnabled(False)
        self.statusBar().showMessage("Preparing simulator snapshot…")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            state = self.canvas.state
            viewer = create_snapshot(
                state.composite_pattern(),
                shape_mask=state.composite_shape(),
                colors=state.composite_colors(),
                config=self.simulation_config,
            )
            viewer.plotter.app_window.signal_close.connect(
                lambda: self._forget_simulation(viewer)
            )
            self.simulations.append(viewer)
            viewer.show(start_event_loop=False)
            self.statusBar().showMessage(
                "Simulator opened with a snapshot of the current pattern."
            )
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
