"""Construct isolated simulator snapshots without a second Qt event loop."""

import json
from pathlib import Path

from .pattern import validate_grid


CONFIG_PATH = Path(__file__).resolve().parents[1] / "simulator" / "data" / "config.json"


def create_snapshot(pixels):
    # Import JAX, VTK, and PyVista only when simulation is requested.
    from simulator.initialization import copy_bend_parameters
    from simulator.mesh.builder import build_mesh
    from simulator.solver import FEMSimulation
    from simulator.visualizer import Visualizer

    snapshot = validate_grid(pixels)
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    bend = copy_bend_parameters(config["physics"])
    mesh = build_mesh(snapshot, bend_parameters=bend)
    simulation = FEMSimulation(
        mesh.nodes, mesh.faces, snapshot, mesh.physics,
        mesh_props=mesh.props, bend_parameters=bend, config=config,
    )
    return Visualizer(simulation)
