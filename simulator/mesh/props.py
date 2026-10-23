from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class PhysicsData(NamedTuple):
    elements: object
    cross_kernels: object
    kernel_rest_lengths: object
    bend_targets: object


@dataclass(frozen=True)
class MeshProps:
    pattern_grid: np.ndarray
    active_mask: np.ndarray
    cell_grid: np.ndarray
    cell_stitches: np.ndarray
    face_stitches: np.ndarray
    source_shape: tuple[int, int]
    active_bounds: tuple[int, int, int, int]
    quad_face_count: int
    triangle_face_count: int
    island_count: int
    face_cell_coords: np.ndarray

    def colorwork_matches_source(self, colorwork_rgb):
        return tuple(np.asarray(colorwork_rgb).shape[:2]) == self.source_shape

    def colorwork_mismatch_message(self, colorwork_rgb):
        image_rows, image_cols = np.asarray(colorwork_rgb).shape[:2]
        source_rows, source_cols = self.source_shape
        return (
            f"Colorwork image is {image_cols} x {image_rows}; "
            f"pattern source is {source_cols} x {source_rows}. "
            "Import an image with matching source dimensions."
        )

    def map_colorwork_to_faces(self, colorwork_rgb):
        colorwork_rgb = np.asarray(colorwork_rgb, dtype=np.uint8)
        if not self.colorwork_matches_source(colorwork_rgb):
            raise ValueError(self.colorwork_mismatch_message(colorwork_rgb))

        row0, col0, row1, col1 = self.active_bounds
        cropped_rgb = colorwork_rgb[row0:row1, col0:col1]
        face_colors = []
        for coords in self.face_cell_coords:
            valid = coords[:, 0] >= 0
            if not np.any(valid):
                face_colors.append([136, 136, 136])
                continue

            cell_coords = coords[valid]
            colors = cropped_rgb[cell_coords[:, 0], cell_coords[:, 1]].astype(np.float32)
            face_colors.append(np.rint(np.mean(colors, axis=0)).astype(np.uint8))

        return np.asarray(face_colors, dtype=np.uint8)


@dataclass(frozen=True)
class MeshBuildResult:
    nodes: object
    faces: object
    physics: PhysicsData
    props: MeshProps
