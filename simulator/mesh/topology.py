from collections import deque

import numpy as np


CARDINAL_OFFSETS = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)

_MISSING_CELL_TRIANGLES = {
    0: ((0, 1), (1, 1), (1, 0)),  # NW missing: use TR, BR, BL
    1: ((0, 1), (1, 2), (1, 1)),  # NE missing: use TL, BR, BL
    2: ((1, 0), (1, 1), (2, 1)),  # SW missing: use TL, TR, BR
    3: ((1, 1), (1, 2), (2, 1)),  # SE missing: use TL, TR, BL
}


def iter_cardinal_neighbors(row, col):
    for row_offset, col_offset in CARDINAL_OFFSETS:
        yield row + row_offset, col + col_offset


def count_active_components(active_mask):
    active_mask = np.asarray(active_mask, dtype=bool)
    visited = np.zeros_like(active_mask, dtype=bool)
    components = 0

    for start_row, start_col in np.argwhere(active_mask):
        start_row = int(start_row)
        start_col = int(start_col)
        if visited[start_row, start_col]:
            continue

        components += 1
        queue = deque([(start_row, start_col)])
        visited[start_row, start_col] = True
        while queue:
            row, col = queue.popleft()
            for next_row, next_col in iter_cardinal_neighbors(row, col):
                if not (
                    0 <= next_row < active_mask.shape[0]
                    and 0 <= next_col < active_mask.shape[1]
                ):
                    continue
                if visited[next_row, next_col] or not active_mask[next_row, next_col]:
                    continue
                visited[next_row, next_col] = True
                queue.append((next_row, next_col))

    return int(components)


def shape_island_warning_message(active_mask):
    island_count = count_active_components(active_mask)
    if island_count <= 1:
        return None
    return (
        f"Shape mask has {island_count} separate islands; "
        "they will simulate as disconnected pieces."
    )


def outside_connected_cells(active_mask):
    active_mask = np.asarray(active_mask, dtype=bool)
    rows, cols = active_mask.shape
    padded_active = np.pad(active_mask, 1, constant_values=False)
    visited = np.zeros_like(padded_active, dtype=bool)
    queue = deque([(0, 0)])
    visited[0, 0] = True

    while queue:
        row, col = queue.popleft()
        for next_row, next_col in iter_cardinal_neighbors(row, col):
            if not (0 <= next_row < rows + 2 and 0 <= next_col < cols + 2):
                continue
            if visited[next_row, next_col] or padded_active[next_row, next_col]:
                continue
            visited[next_row, next_col] = True
            queue.append((next_row, next_col))

    return visited[1:-1, 1:-1] & ~active_mask


def build_corner_triangles(active_mask, node_map, pattern_grid):
    active_mask = np.asarray(active_mask, dtype=bool)
    pattern_grid = np.asarray(pattern_grid)
    outside = outside_connected_cells(active_mask)
    rows, cols = active_mask.shape
    triangles = []
    triangle_stitches = []
    triangle_cell_coords = []

    for row in range(rows - 1):
        for col in range(cols - 1):
            block = active_mask[row:row + 2, col:col + 2].reshape(-1)
            if int(np.count_nonzero(block)) != 3:
                continue

            missing_idx = int(np.where(~block)[0][0])
            missing_row = row + missing_idx // 2
            missing_col = col + missing_idx % 2
            if not outside[missing_row, missing_col]:
                continue

            triangle = []
            for dr, dc in _MISSING_CELL_TRIANGLES[missing_idx]:
                node_idx = int(node_map[row + dr, col + dc])
                if node_idx < 0:
                    triangle = []
                    break
                triangle.append(node_idx)
            if not triangle:
                continue

            active_coords = []
            for local_idx, is_active in enumerate(block):
                if not is_active:
                    continue
                active_coords.append((row + local_idx // 2, col + local_idx % 2))

            stitches = [int(pattern_grid[r, c]) for r, c in active_coords]
            triangle_stitch = stitches[0] if all(stitch == stitches[0] for stitch in stitches) else 1

            padded_coords = np.full((3, 2), -1, dtype=np.int32)
            for idx, (cell_row, cell_col) in enumerate(active_coords[:3]):
                padded_coords[idx] = (cell_row, cell_col)

            triangles.append(triangle)
            triangle_stitches.append(triangle_stitch)
            triangle_cell_coords.append(padded_coords)

    return triangles, triangle_stitches, triangle_cell_coords
