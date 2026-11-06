# Shared grid/raster math. Components and the Qt canvas can use this without Qt.
import math

import numpy as np


def shape_boundary_segments(mask):
    # Yield merged axis-aligned cell edges around included cells, including holes.
    mask = np.asarray(mask, dtype=np.bool_)
    height, width = mask.shape
    padded = np.pad(mask, 1, constant_values=False)
    horizontal = padded[:-1, 1:-1] != padded[1:, 1:-1]
    vertical = padded[1:-1, :-1] != padded[1:-1, 1:]

    def runs(edges):
        changes = np.diff(np.pad(edges.astype(np.int8), (1, 1)))
        return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))

    for y in range(height + 1):
        for start, end in runs(horizontal[y]):
            yield (int(start), y), (int(end), y)
    for x in range(width + 1):
        for start, end in runs(vertical[:, x]):
            yield (x, int(start)), (x, int(end))


def line_cells(start: tuple[int, int], end: tuple[int, int]):
    # Bresenham cells connecting two integer grid coordinates.
    # basically point snapping:
    x, y = start
    x1, y1 = end
    dx, dy = abs(x1 - x), -abs(y1 - y)
    sx, sy = (1 if x < x1 else -1), (1 if y < y1 else -1)
    error = dx + dy
    while True:
        yield x, y
        if x == x1 and y == y1:
            return
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


def clipped_cells(start, end, width, height):
    # Keep the original Bresenham phase while clipping. Restarting the stroke at
    # a clipped endpoint shifts some pixels when resizing or flattening a line.
    x, y = start
    dx, dy = abs(end[0] - x), abs(end[1] - y)
    sx, sy = (1 if end[0] >= x else -1), (1 if end[1] >= y else -1)
    if dx == dy == 0:
        if 0 <= x < width and 0 <= y < height:
            yield x, y
        return
    horizontal = dx >= dy
    major, minor = (dx, dy) if horizontal else (dy, dx)
    origin, direction, limit = (x, sx, width) if horizontal else (y, sy, height)
    first = max(0, -origin if direction > 0 else origin - limit + 1)
    last = min(major, limit - 1 - origin if direction > 0 else origin)
    for step in range(first, last + 1):
        offset = (2 * step * minor + major) // (2 * major)
        col = x + sx * (step if horizontal else offset)
        row = y + sy * (offset if horizontal else step)
        if 0 <= col < width and 0 <= row < height:
            yield col, row


def stroke_spans(start, end, width, height, *, stroke_width=1, stroke_height=1):
    # Sweep a rectangular brush along a line, yielding non-overlapping row spans.
    left, top = (stroke_width - 1) // 2, (stroke_height - 1) // 2
    right, bottom = stroke_width // 2, stroke_height // 2
    shifted_start = (start[0] + right, start[1] + bottom)
    shifted_end = (end[0] + right, end[1] + bottom)
    first = np.full(height, width, dtype=np.intp)
    last = np.zeros(height, dtype=np.intp)
    for col, row in clipped_cells(
        shifted_start, shifted_end, width + stroke_width - 1, height + stroke_height - 1,
    ):
        col, row = col - right, row - bottom
        x0, x1 = max(0, col - left), min(width, col + right + 1)
        y0, y1 = max(0, row - top), min(height, row + bottom + 1)
        # A Bresenham path is monotonic, so its rectangles cover one contiguous
        # span per row. Merge them before painting to avoid repeated cell writes.
        np.minimum(first[y0:y1], x0, out=first[y0:y1])
        np.maximum(last[y0:y1], x1, out=last[y0:y1])
    for row in np.flatnonzero(first < last):
        yield int(row), int(first[row]), int(last[row])


def point_distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def point_segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    fraction = 0 if length_squared == 0 else max(0, min(1,
        ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared,
    ))
    closest = (start[0] + dx * fraction, start[1] + dy * fraction)
    return point_distance(point, closest)
