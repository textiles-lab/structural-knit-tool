# additional forces/constraints used for nudge or dragging interactions.
import jax.numpy as jnp
import numpy as np
from jax import jit

from .optimize import step_with_free_node_mask


@jit
def apply_nudge_force(current_nodes, picked_point, direction, radius, amount):
    offsets = current_nodes - picked_point
    radius_sq = jnp.maximum(radius**2, 1e-6)
    weights = jnp.exp(-jnp.sum(offsets**2, axis=1) / (2.0 * radius_sq))
    return current_nodes.at[:, 2].add(weights * (amount * direction))


@jit
def apply_dirichlet_constraints(current_nodes, node_indices, target_positions):
    return current_nodes.at[node_indices].set(target_positions)


# We need a special stepping function to account for extra forces + dichirilet condition.
@jit
def step_with_dirichlet(
    current_nodes,
    rest_nodes,
    physics,
    k_values,
    node_indices,
    target_positions,
):
    constrained_nodes = apply_dirichlet_constraints(
        current_nodes, node_indices, target_positions
    )
    free_node_mask = jnp.ones((current_nodes.shape[0],), dtype=bool)
    free_node_mask = free_node_mask.at[node_indices].set(False)[:, None]
    next_nodes = step_with_free_node_mask(
        constrained_nodes,
        rest_nodes,
        physics,
        k_values,
        free_node_mask,
    )
    return apply_dirichlet_constraints(next_nodes, node_indices, target_positions)


def select_quad_patch_nodes(
    current_nodes,
    elements,
    picked_point,
    cell_grid,
    patch_cells,
):
    nodes = np.asarray(current_nodes)
    element_nodes = np.asarray(elements, dtype=np.int32)
    picked = np.asarray(picked_point, dtype=float)
    cell_grid = np.asarray(cell_grid, dtype=np.int32)

    if element_nodes.size == 0 or cell_grid.size == 0:
        return np.array([], dtype=np.int32)

    centroids = np.mean(nodes[element_nodes], axis=1)
    closest_element_index = int(np.argmin(np.linalg.norm(centroids - picked, axis=1)))
    matches = np.argwhere(cell_grid == closest_element_index)
    if matches.size == 0:
        return np.unique(element_nodes[closest_element_index].reshape(-1)).astype(
            np.int32
        )
    cell_row, cell_col = matches[0]

    stitch_rows, stitch_cols = cell_grid.shape
    patch_rows = min(int(patch_cells), stitch_rows)
    patch_cols = min(int(patch_cells), stitch_cols)
    row_start = int(np.clip(cell_row, 0, stitch_rows - patch_rows))
    col_start = int(np.clip(cell_col, 0, stitch_cols - patch_cols))

    patch_cell_indices = [
        int(cell_grid[row, col])
        for row in range(row_start, row_start + patch_rows)
        for col in range(col_start, col_start + patch_cols)
        if cell_grid[row, col] >= 0
    ]
    if not patch_cell_indices:
        patch_cell_indices = [closest_element_index]
    patch_nodes = element_nodes[patch_cell_indices].reshape(-1)
    return np.unique(patch_nodes).astype(np.int32)
