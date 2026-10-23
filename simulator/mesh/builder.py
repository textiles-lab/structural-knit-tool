import jax.numpy as jnp
import numpy as np

from ..initialization import initialize_physics_data
from ..kernel import get_reference_centroid_lengths
from .topology import build_corner_triangles, count_active_components
from .props import MeshBuildResult, MeshProps


def _active_bounds(active_mask):
    active_rows, active_cols = np.where(active_mask)
    if active_rows.size == 0:
        raise ValueError("Shape mask has no active stitch pixels.")
    return (
        int(active_rows.min()),
        int(active_cols.min()),
        int(active_rows.max() + 1),
        int(active_cols.max() + 1),
    )


def _normalize_inputs(pattern, shape_mask):
    pattern = np.asarray(pattern, dtype=np.uint8)
    if pattern.ndim != 2:
        raise ValueError("Pattern must be a 2D stitch array.")

    source_shape = tuple(int(v) for v in pattern.shape)
    if shape_mask is None:
        active_mask = np.ones(pattern.shape, dtype=bool)
    else:
        active_mask = np.asarray(shape_mask, dtype=bool)
        if active_mask.shape != pattern.shape:
            raise ValueError(
                "Pattern and shape mask dimensions must match; "
                f"pattern is {pattern.shape[1]} x {pattern.shape[0]}, "
                f"shape is {active_mask.shape[1]} x {active_mask.shape[0]}."
            )

    bounds = _active_bounds(active_mask)
    row0, col0, row1, col1 = bounds
    return (
        pattern[row0:row1, col0:col1].copy(),
        active_mask[row0:row1, col0:col1].copy(),
        source_shape,
        bounds,
    )



def full_ref_nodes(stitch_rows, stitch_cols, stitch_width, stitch_height):
    node_rows, node_cols = stitch_rows + 1, stitch_cols + 1
    x = jnp.arange(node_cols) * stitch_width
    y = jnp.arange(node_rows) * stitch_height
    X, Y = jnp.meshgrid(x, y)
    node_map = np.arange(node_rows * node_cols, dtype=np.int32).reshape(node_rows, node_cols)
    nodes = jnp.stack(
        [X.flatten(), Y.flatten(), jnp.zeros_like(X.flatten())],
        axis=-1,
    )
    return nodes, node_map


def sparse_ref_nodes(active_mask, stitch_width, stitch_height):
    node_map = np.full((active_mask.shape[0] + 1, active_mask.shape[1] + 1), -1, dtype=np.int32)
    nodes = []

    def ensure_node(row, col):
        node_idx = int(node_map[row, col])
        if node_idx >= 0:
            return node_idx
        node_idx = len(nodes)
        node_map[row, col] = node_idx
        nodes.append((col * stitch_width, row * stitch_height, 0.0))
        return node_idx

    for row, col in np.argwhere(active_mask):
        ensure_node(row, col)
        ensure_node(row, col + 1)
        ensure_node(row + 1, col)
        ensure_node(row + 1, col + 1)

    return jnp.asarray(nodes, dtype=jnp.float32), node_map


def quad_topology(pattern_grid, active_mask, node_map):
    faces = []
    elements = []
    cell_stitches = []
    face_stitches = []
    face_cell_coords = []
    cell_grid = np.full(active_mask.shape, -1, dtype=np.int32)

    for row in range(active_mask.shape[0]):
        for col in range(active_mask.shape[1]):
            if not active_mask[row, col]:
                continue

            n0 = int(node_map[row, col])
            n1 = int(node_map[row, col + 1])
            n2 = int(node_map[row + 1, col])
            n3 = int(node_map[row + 1, col + 1])
            cell_idx = len(elements)
            stitch = int(pattern_grid[row, col])

            faces.append([4, n0, n1, n3, n2])
            elements.append([n0, n1, n3, n2])
            cell_grid[row, col] = cell_idx
            cell_stitches.append(stitch)
            face_stitches.append(stitch)
            face_cell_coords.append(np.array([[row, col], [-1, -1], [-1, -1]], dtype=np.int32))

    return faces, elements, cell_grid, cell_stitches, face_stitches, face_cell_coords


def build_mesh(pattern, shape_mask=None, bend_parameters=None):
    pattern_grid, active_mask, source_shape, active_bounds = _normalize_inputs(pattern, shape_mask)
    stitch_rows, stitch_cols = pattern_grid.shape
    stitch_width, stitch_height =  get_reference_centroid_lengths()

    if np.all(active_mask):
        nodes, node_map = full_ref_nodes(
            stitch_rows,
            stitch_cols,
            stitch_width,
            stitch_height,
        )
    else:
        # shape is masked in simulation.
        nodes, node_map = sparse_ref_nodes(
            active_mask,
            stitch_width,
            stitch_height,
        )

    faces, elements, cell_grid, cell_stitches, face_stitches, face_cell_coords = quad_topology(
        pattern_grid,
        active_mask,
        node_map,
    )
    quad_face_count = len(faces)

    triangles, triangle_stitches, triangle_cell_coords = build_corner_triangles(
        active_mask,
        node_map,
        pattern_grid,
    )
    for triangle, stitch, coords in zip(triangles, triangle_stitches, triangle_cell_coords):
        faces.append([3, *triangle])
        face_stitches.append(int(stitch))
        face_cell_coords.append(coords)

    physics = initialize_physics_data(
        elements=elements,
        pattern_grid=pattern_grid,
        active_mask=active_mask,
        cell_grid=cell_grid,
        flat_centroid_lengths=(stitch_width, stitch_height),
        bend_parameters=bend_parameters,
    )
    props = MeshProps(
        pattern_grid=np.asarray(pattern_grid, dtype=np.uint8),
        active_mask=np.asarray(active_mask, dtype=bool),
        cell_grid=np.asarray(cell_grid, dtype=np.int32),
        cell_stitches=np.asarray(cell_stitches, dtype=np.uint8),
        face_stitches=np.asarray(face_stitches, dtype=np.uint8),
        source_shape=source_shape,
        active_bounds=active_bounds,
        quad_face_count=quad_face_count,
        triangle_face_count=len(triangles),
        island_count=count_active_components(active_mask),
        face_cell_coords=np.asarray(face_cell_coords, dtype=np.int32).reshape(-1, 3, 2),
    )

    flat_faces = [value for face in faces for value in face]

    return MeshBuildResult(
        nodes=nodes,
        faces=jnp.asarray(flat_faces, dtype=jnp.int32),
        physics=physics,
        props=props,
    )
