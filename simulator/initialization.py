from dataclasses import dataclass, fields, replace
import json

import jax.numpy as jnp
import numpy as np

from .kernel import get_kernel_rest_lengths
from .mesh.props import PhysicsData


@dataclass(frozen=True)
class BendParameters:
    knit_bend_h: float
    knit_bend_stiff: float
    interlock_bend_stiff: float


# for non-destructive copying of the parameter:
def copy_bend_parameters(bend_parameters=None):
    if bend_parameters is None:
        with open("data/config.json", encoding="utf-8") as file:
            bend_parameters = json.load(file)["physics"]
    if isinstance(bend_parameters, dict):
        return BendParameters(
            **{
                field.name: float(bend_parameters[field.name])
                for field in fields(BendParameters)
            }
        )
    return replace(bend_parameters)


def bend_target_for_stitch(
    stitch_type, stitch_width, stitch_height, bend_parameters=None
):
    bend_parameters = copy_bend_parameters(bend_parameters)
    knit_bend_h = bend_parameters.knit_bend_h
    knit_bend_v = -knit_bend_h

    if stitch_type == 0:
        return (
            knit_bend_h * stitch_width,
            knit_bend_v * stitch_height,
            bend_parameters.knit_bend_stiff,
        )
    if stitch_type == 1:
        return 0.0, 0.0, bend_parameters.interlock_bend_stiff
    if stitch_type == 2:
        return (
            -knit_bend_h * stitch_width,
            -knit_bend_v * stitch_height,
            bend_parameters.knit_bend_stiff,
        )
    raise ValueError(f"Unknown stitch type: {stitch_type}")


def _has_full_cross(active_mask, row, col):
    rows, cols = active_mask.shape
    return (
        0 < row < rows - 1
        and 0 < col < cols - 1
        and active_mask[row, col]
        and active_mask[row, col - 1]
        and active_mask[row, col + 1]
        and active_mask[row - 1, col]
        and active_mask[row + 1, col]
    )


def build_cross_kernel_data(
    pattern_grid,
    active_mask,
    cell_grid,
    flat_centroid_lengths,
    bend_parameters=None,
):
    """Build centered stretch/bend kernels from the active physics-cell grid."""
    bend_parameters = copy_bend_parameters(bend_parameters)
    stitch_width, stitch_height = flat_centroid_lengths
    cross_kernels = []
    kernel_rest_lengths = []
    bend_targets = []

    for row in range(active_mask.shape[0]):
        for col in range(active_mask.shape[1]):
            if not _has_full_cross(active_mask, row, col):
                continue

            cross_kernels.append(
                [
                    int(cell_grid[row, col]),
                    int(cell_grid[row, col - 1]),
                    int(cell_grid[row, col + 1]),
                    int(cell_grid[row - 1, col]),
                    int(cell_grid[row + 1, col]),
                ]
            )

            rest_lengths = get_kernel_rest_lengths(pattern_grid, row, col)
            if rest_lengths is None:
                rest_lengths = flat_centroid_lengths
            kernel_rest_lengths.append(rest_lengths)
            bend_targets.append(
                bend_target_for_stitch(
                    int(pattern_grid[row, col]),
                    stitch_width,
                    stitch_height,
                    bend_parameters,
                )
            )

    return cross_kernels, kernel_rest_lengths, bend_targets


def _pack_physics_data(elements, cross_kernels, kernel_rest_lengths, bend_targets):
    return PhysicsData(
        elements=jnp.asarray(elements, dtype=jnp.int32).reshape(-1, 4),
        cross_kernels=jnp.asarray(cross_kernels, dtype=jnp.int32).reshape(-1, 5),
        kernel_rest_lengths=jnp.asarray(kernel_rest_lengths, dtype=jnp.float32).reshape(
            -1, 2
        ),
        bend_targets=jnp.asarray(bend_targets, dtype=jnp.float32).reshape(-1, 3),
    )


def initialize_physics_data(
    elements,
    pattern_grid,
    active_mask,
    cell_grid,
    flat_centroid_lengths,
    bend_parameters=None,
):
    # Convert mesh topology and stitch data into the fixed JAX physics payload
    cross_kernels, kernel_rest_lengths, bend_targets = build_cross_kernel_data(
        pattern_grid,
        active_mask,
        cell_grid,
        flat_centroid_lengths,
        bend_parameters,
    )
    return _pack_physics_data(
        elements,
        cross_kernels,
        kernel_rest_lengths,
        bend_targets,
    )


def create_mesh(pattern, shape_mask=None):
    from .mesh.builder import build_mesh

    return build_mesh(pattern, shape_mask=shape_mask)


def create_square_mesh(pattern):
    from .mesh.builder import build_mesh

    result = build_mesh(pattern)
    return result.nodes, result.faces, result.physics
