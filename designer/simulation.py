# Open a simulator viewer from the editor's committed layer snapshots.
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).resolve().parents[1] / "simulator" / "data" / "config.json"


def load_config(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def create_snapshot(pixels, shape_mask=None, colors=None, *, config=None):
    # Import JAX, VTK, and PyVista only when simulation is requested.
    from simulator.initialization import copy_bend_parameters
    from simulator.mesh.builder import build_mesh
    from simulator.solver import FEMSimulation
    from simulator.visualizer import Visualizer

    snapshot = np.array(pixels, dtype=np.uint8, copy=True)
    shape = None if shape_mask is None else np.array(shape_mask, dtype=bool, copy=True)
    colorwork = None if colors is None else np.array(colors, dtype=np.uint8, copy=True)
    config = load_config(CONFIG_PATH) if config is None else deepcopy(config)
    bend = copy_bend_parameters(config["physics"])
    mesh = build_mesh(snapshot, shape_mask=shape, bend_parameters=bend)
    simulation = FEMSimulation(
        mesh.nodes,
        mesh.faces,
        snapshot,
        mesh.physics,
        mesh_props=mesh.props,
        shape_mask=shape,
        bend_parameters=bend,
        config=config,
    )
    return Visualizer(simulation, colorwork)
