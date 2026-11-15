# Main code for visualization/rendering of 3D Structural knit mesh

import json
from types import SimpleNamespace

import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from qtpy import QtCore, QtGui, QtWidgets
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser

from .initialization import copy_bend_parameters
from .mesh.builder import build_mesh
from .mesh.pattern_io import load_pattern_image, load_shape_mask, read_colorwork_rgb
from .nudge_drag import select_quad_patch_nodes
from .solver import FEMSimulation

# Knit, Interlock, and Purl stitch colors.
STITCH_COLORS = np.array(
    [[162, 43, 89], [245, 181, 200], [255, 255, 255]], dtype=np.uint8
)
ZERO = 1e-8


# ------------------ Camera Controls ------------------------
def _intersect_ray_with_plane(ray_origin, ray_direction, plane_point, plane_normal):
    ray_origin = np.asarray(ray_origin, dtype=float)
    ray_direction = np.asarray(ray_direction, dtype=float)
    plane_point = np.asarray(plane_point, dtype=float)
    plane_normal = np.asarray(plane_normal, dtype=float)

    denominator = float(np.dot(ray_direction, plane_normal))
    if abs(denominator) < ZERO:
        return None

    distance = float(np.dot(plane_point - ray_origin, plane_normal) / denominator)
    return ray_origin + ray_direction * distance


def _screen_position_to_world_on_plane(
    plotter, mouse_position, plane_point, plane_normal
):
    renderer = plotter.iren.get_poked_renderer()
    if renderer is None:
        renderer = plotter.renderer

    x, y = mouse_position
    ray_origin = _display_to_world(renderer, x, y, 0.0)
    ray_end = _display_to_world(renderer, x, y, 1.0)
    ray_direction = ray_end - ray_origin
    ray_direction /= np.linalg.norm(ray_direction) + ZERO

    return _intersect_ray_with_plane(
        ray_origin,
        ray_direction,
        plane_point,
        plane_normal,
    )


def _camera_view_plane_normal(camera):
    camera_position = np.asarray(camera.position, dtype=float)
    focal_point = np.asarray(camera.focal_point, dtype=float)
    normal = focal_point - camera_position
    return normal / (np.linalg.norm(normal) + ZERO)


def _display_to_world(renderer, x, y, z):
    renderer.SetDisplayPoint(float(x), float(y), float(z))
    renderer.DisplayToWorld()
    world_point = np.asarray(renderer.GetWorldPoint(), dtype=float)
    if abs(float(world_point[3])) > ZERO:
        return world_point[:3] / world_point[3]
    return world_point[:3]


# ------------------ Load and render simulation ------------------------
def load_simulation(input_path, shape_path=None, pattern_path=None, config_path=None):
    """Validate images and construct a simulation before opening any windows."""
    with open(config_path or "data/config.json", encoding="utf-8") as file:
        config = json.load(file)
    stitches = load_pattern_image(input_path)
    shape = load_shape_mask(shape_path) if shape_path is not None else None
    colors = read_colorwork_rgb(pattern_path) if pattern_path is not None else None
    if colors is not None and colors.shape[:2] != stitches.shape:
        raise ValueError("Colorwork and input image dimensions must match.")
    bend = copy_bend_parameters(config["physics"])
    mesh = build_mesh(stitches, shape_mask=shape, bend_parameters=bend)
    simulation = FEMSimulation(
        mesh.nodes,
        mesh.faces,
        stitches,
        mesh.physics,
        mesh_props=mesh.props,
        shape_mask=shape,
        bend_parameters=bend,
        config=config,
    )
    return simulation, colors


def run(input_path, shape_path=None, pattern_path=None, config_path=None):
    """Load an input image and run the viewer until its window closes."""
    simulation, colors = load_simulation(
        input_path, shape_path, pattern_path, config_path
    )
    viewer = Visualizer(simulation, colors)
    try:
        viewer.show()
    except Exception:
        viewer.plotter.close()
        raise
    return viewer


class Visualizer:
    def __init__(self, simulation, colorwork=None):
        self.simulation = simulation
        self.settings = simulation.config["interaction"]
        self.paused = False
        self.closed = False
        self.mode = "nudge"
        self.drag = None
        self.rotate_position = None
        self.mesh = pv.PolyData(np.asarray(simulation.current_nodes), simulation.faces)
        base_colors = STITCH_COLORS[simulation.mesh_props.face_stitches]
        self.mesh.cell_data["Colors"] = (
            simulation.mesh_props.map_colorwork_to_faces(colorwork, base_colors)
            if colorwork is not None
            else base_colors
        )
        self.plotter = BackgroundPlotter(
            show=False,
            menu_bar=False,
            toolbar=False,
            auto_update=False,
            title="Structural Knit Simulator",
        )
        try:
            self.plotter.set_background("white")
            self.mesh_actor = self.plotter.add_mesh(
                self.mesh,
                scalars="Colors",
                rgb=True,
                show_edges=False,
                show_scalar_bar=False,
            )
            self.plotter.view_isometric(negative=True)
            self.plotter.camera.up = (0, 0, -1)
            self._setup_toolbar()
            self._setup_input()
            self.timer = QtCore.QTimer(self.plotter.app_window)
            self.timer.setInterval(simulation.config["simulation"]["frame_interval_ms"])
            self.timer.timeout.connect(self.update)
            self.plotter.app_window.signal_close.connect(self.close)
        except Exception:
            self.plotter.close()
            raise

    def _setup_toolbar(self):
        self.toolbar = self.plotter.app_window.addToolBar("Simulation")
        self.toolbar.setMovable(False)

        def action(label, callback, checkable=False):
            item = QtGui.QAction(label, self.toolbar)
            item.setCheckable(checkable)
            signal = item.toggled if checkable else item.triggered
            signal.connect(callback)
            self.toolbar.addAction(item)
            return item

        self.pause_action = action("Pause", self.set_paused, checkable=True)
        self.restart_action = action("Restart", self.restart)
        self.toolbar.addSeparator()
        self.mode_group = QtGui.QActionGroup(self.toolbar)
        self.mode_actions = {}
        for mode in ("nudge", "drag"):
            item = action(
                mode.title(),
                lambda checked, mode=mode: self.set_mode(mode) if checked else None,
                checkable=True,
            )
            self.mode_group.addAction(item)
            self.mode_actions[mode] = item
        self.mode_actions["nudge"].setChecked(True)
        self.mesh_lines_action = action(
            "Mesh lines", self.set_mesh_lines, checkable=True
        )
        self.toolbar.addSeparator()
        self.toolbar.addWidget(QtWidgets.QLabel(" Steps per Frame ", self.toolbar))
        self.steps = QtWidgets.QSpinBox(self.toolbar)
        self.steps.setRange(1, 20)
        self.steps.setValue(self.simulation.steps_per_frame)
        self.steps.valueChanged.connect(self.simulation.set_steps_per_frame)
        self.toolbar.addWidget(self.steps)

    def _setup_input(self):
        self.plotter.track_click_position(lambda _: self.nudge(1.0), side="left")
        self.plotter.track_click_position(lambda _: self.nudge(-1.0), side="right")
        for key, callback in (
            ("space", self.pause_action.trigger),
            ("r", self.restart_action.trigger),
            ("n", self.mode_actions["nudge"].trigger),
            ("d", self.mode_actions["drag"].trigger),
        ):
            self.plotter.add_key_event(key, lambda callback=callback: callback())
        for event, callback in (
            ("LeftButtonPressEvent", self.start_drag),
            ("RightButtonPressEvent", self.start_rotation),
            ("MouseMoveEvent", self.mouse_move),
            ("LeftButtonReleaseEvent", self.end_interaction),
            ("RightButtonReleaseEvent", self.end_interaction),
            ("EndInteractionEvent", self.end_interaction),
            ("LeaveEvent", self.end_interaction),
            ("MouseWheelForwardEvent", lambda *_: self.zoom(1.2)),
            ("MouseWheelBackwardEvent", lambda *_: self.zoom(1 / 1.2)),
        ):
            self.plotter.iren.add_observer(event, callback)

    def show(self, start_event_loop=True):
        window = self.plotter.app_window
        window.show()
        if self.simulation.config["simulation"]["warm_up"]:
            window.statusBar().showMessage("Warming up JAX…")
            self.toolbar.setEnabled(False)
            try:
                QtWidgets.QApplication.processEvents(
                    QtCore.QEventLoop.ExcludeUserInputEvents
                )
                self.simulation.warm_up()
            finally:
                self.toolbar.setEnabled(True)
        window.statusBar().showMessage(
            "Nudge: left/right click; Drag: left drag fabric, right drag camera ; Space: pause ; R: restart"
        )
        self.timer.start()
        if start_event_loop:
            self.plotter.app.exec_()

    def update(self):
        if self.closed:
            return
        buttons = QtWidgets.QApplication.mouseButtons()
        if self.drag is not None and not buttons & QtCore.Qt.LeftButton:
            self.end_interaction()
        if self.rotate_position is not None and not buttons & QtCore.Qt.RightButton:
            self.rotate_position = None
        if not self.paused and not self.simulation.is_relaxed:
            self.simulation.step_frame()
            self.refresh()

    def refresh(self):
        self.mesh.points = np.asarray(self.simulation.current_nodes)
        self.plotter.render()

    def set_paused(self, paused):
        self.paused = bool(paused)
        with QtCore.QSignalBlocker(self.pause_action):
            self.pause_action.setChecked(self.paused)

    def set_mesh_lines(self, visible):
        self.mesh_actor.prop.show_edges = visible
        self.plotter.render()

    def restart(self):
        self.end_interaction()
        self.simulation.restart()
        self.refresh()

    def set_mode(self, mode):
        camera = self.plotter.camera.copy()
        self.end_interaction()
        self.mode = mode
        for name, action in self.mode_actions.items():
            with QtCore.QSignalBlocker(action):
                action.setChecked(name == mode)
        if mode == "nudge":
            self.plotter.enable_trackball_style()
        else:
            self.plotter.iren.style = vtkInteractorStyleUser()
        style = self.plotter.iren.interactor.GetInteractorStyle()
        style.SetDefaultRenderer(self.plotter.renderer)
        style.SetCurrentRenderer(self.plotter.renderer)
        self.plotter.camera.DeepCopy(camera)
        self.plotter.render()

    def nudge(self, direction):
        if self.closed or self.mode != "nudge":
            return
        point = self.plotter.pick_click_position()
        if point is not None and np.all(np.isfinite(point)):
            self.simulation.nudge(point, direction)
            self.refresh()

    def mouse_position(self):
        return self.plotter.iren.interactor.GetEventPosition()

    def zoom(self, factor):
        if not self.closed and self.mode == "drag":
            self.plotter.camera.Zoom(factor)
            self.plotter.reset_camera_clipping_range()
            self.plotter.render()

    def start_drag(self, *_):
        if self.closed or self.mode != "drag":
            return
        self.end_interaction()
        self.plotter.store_click_position()
        point = self.plotter.pick_click_position()
        if point is None or not np.all(np.isfinite(point)):
            return
        nodes = np.asarray(self.simulation.current_nodes)
        indices = select_quad_patch_nodes(
            nodes,
            self.simulation.physics.elements,
            point,
            self.simulation.mesh_props.cell_grid,
            self.settings["drag_patch_cells"],
        )
        if indices.size == 0:
            return
        anchors = nodes[indices].copy()
        plane = anchors.mean(axis=0)
        normal = _camera_view_plane_normal(self.plotter.camera)
        mouse = self.mouse_position()
        cursor = _screen_position_to_world_on_plane(self.plotter, mouse, plane, normal)
        if cursor is not None:
            self.drag = SimpleNamespace(
                anchors=anchors, plane=plane, normal=normal, cursor=cursor, mouse=mouse
            )
            self.simulation.begin_drag_constraint(indices, anchors)

    def start_rotation(self, *_):
        if not self.closed and self.mode == "drag":
            self.end_interaction()
            self.rotate_position = self.mouse_position()

    def mouse_move(self, *_):
        if self.closed:
            return
        mouse = self.mouse_position()
        buttons = QtWidgets.QApplication.mouseButtons()
        if self.rotate_position is not None:
            if not buttons & QtCore.Qt.RightButton:
                self.end_interaction()
                return
            dx, dy = np.subtract(mouse, self.rotate_position)
            camera = self.plotter.camera
            sensitivity = self.settings["camera_rotate_sensitivity"]
            camera.Azimuth(-dx * sensitivity)
            camera.Elevation(dy * sensitivity)
            camera.OrthogonalizeViewUp()
            self.rotate_position = mouse
            self.plotter.reset_camera_clipping_range()
            self.plotter.render()
        elif self.drag is not None:
            if not buttons & QtCore.Qt.LeftButton:
                self.end_interaction()
                return
            if mouse == self.drag.mouse:
                return
            cursor = _screen_position_to_world_on_plane(
                self.plotter, mouse, self.drag.plane, self.drag.normal
            )
            if cursor is None:
                return
            delta = (cursor - self.drag.cursor) * self.settings["drag_strength"]
            self.simulation.update_drag_constraint(self.drag.anchors + delta)
            if not self.paused:
                self.simulation.step_solver_steps(self.settings["drag_response_steps"])
            self.drag.mouse = mouse
            self.refresh()

    def end_interaction(self, *_):
        if self.simulation.drag_constraint_indices is not None:
            self.simulation.clear_drag_constraint()
        self.drag = None
        self.rotate_position = None

    def close(self):
        self.closed = True
        self.timer.stop()
        self.end_interaction()
