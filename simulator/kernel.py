# The simulator has a grid of stitch cells, and each interior cell can be viewed
# through a 5-stitch cross:
#
#             top
#             |
#    left - center - right
#             |
#           bottom

# The data in `neighborhoods.json`` gives measured full-width/full-height rest
# lengths for a local kernel. This simulator approximates those kernel springs
# w ith C-centered centroid rest lengths, so each horizontal target is
# `width / 2` and each vertical target is ``height / 2``.

import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

_KERNEL_DATA_PATH = Path(__file__).resolve().parent / "data" / "neighborhoods.json"

# Image/stitch IDs used by the simulator:
#   0 = knit, 1 = interlock, 2 = purl.
# The stitch-kernel table only covers binary knit/purl neighborhoods. When a
# local cross touches interlock, we return no kernel rest length and let the
# caller keep that part of the sheet at its current in-plane size.
_STITCH_TO_KERNEL_CHAR = {0: "k", 2: "p"}
_JERSEY_KERNEL_KEY = "k.kkk.k"

# Back-face symmetry: a knit seen from the back behaves like a purl, and a purl
# seen from the back behaves like a knit. Width and height stay attached to the
# same course/wale axes; only the front/back stitch identity changes.
_KERNEL_CHAR_FLIP = {"k": "p", "p": "k"}


def _parse_kernel_key(key):
    top, row, bottom = key.split(".")
    if len(top) != 1 or len(row) != 3 or len(bottom) != 1:
        raise ValueError(f"Invalid neighborhood kernel key: {key}")
    return top, row[0], row[1], row[2], bottom


def _format_kernel_key(kernel):
    top, left, center, right, bottom = kernel
    return f"{top}.{left}{center}{right}.{bottom}"


def _flip_kernel_to_back(kernel):
    return tuple(_KERNEL_CHAR_FLIP[c] for c in kernel)


def _rotate_kernel_180(kernel):
    top, left, center, right, bottom = kernel
    return bottom, right, center, left, top


def _equivalent_kernel_keys(kernel):
    seen = set()
    stack = [tuple(kernel)]
    while stack:
        curr = stack.pop()
        if curr in seen:
            continue
        seen.add(curr)
        stack.append(_flip_kernel_to_back(curr))
        stack.append(_rotate_kernel_180(curr))
    return {_format_kernel_key(k) for k in seen}


@lru_cache(maxsize=1)
def _load_stitch_kernels():
    # Load and symmetry-expand the knit/purl stitch-kernel table.
    with _KERNEL_DATA_PATH.open("r", encoding="utf-8") as f:
        raw_kernels = json.load(f)

    grouped_targets = {}
    for key, target in raw_kernels.items():
        canonical = min(_equivalent_kernel_keys(_parse_kernel_key(key)))
        grouped_targets.setdefault(canonical, []).append(
            (float(target["width"]), float(target["height"]))
        )

    expanded = {}
    for canonical, targets in grouped_targets.items():
        width = float(np.mean([target[0] for target in targets]))
        height = float(np.mean([target[1] for target in targets]))

        for key in _equivalent_kernel_keys(_parse_kernel_key(canonical)):
            expanded[key] = (width, height)

    # There are 2^5 possible knit/purl crosses. If the kernel basis plus
    # symmetry cannot cover them all, the target-size lookup is incomplete.
    all_knit_purl_keys = {
        _format_kernel_key(kernel) for kernel in product(("k", "p"), repeat=5)
    }
    missing = all_knit_purl_keys - set(expanded)
    if missing:
        raise ValueError(
            "Neighborhood kernel data does not cover all knit/purl symmetries; "
            f"missing {len(missing)} expanded keys."
        )

    return expanded


def _is_interior_cell(pattern, i, j):
    # A full 5-stitch cross needs top/left/right/bottom neighbors.
    rows, cols = pattern.shape
    return 0 < i < rows - 1 and 0 < j < cols - 1


def _kernel_key_from_pattern(pattern, i, j):
    # Read the local 5-stitch cross centered at ``pattern[i, j]``.
    #
    # Returns None when the cross touches interlock. That is a deliberate
    # statement of missing data, not an error: the caller can then keep the
    # current in-plane size rather than inventing a kernel target.
    vals = [
        pattern[i - 1, j],
        pattern[i, j - 1],
        pattern[i, j],
        pattern[i, j + 1],
        pattern[i + 1, j],
    ]
    chars = [_STITCH_TO_KERNEL_CHAR.get(int(v)) for v in vals]
    if any(c is None for c in chars):
        return None
    return _format_kernel_key(chars)


def get_kernel_rest_lengths(pattern, i, j):
    # Return (horizontal, vertical) target centroid rest lengths for one cross.
    #
    # The raw table stores full L-R and T-B kernel rest lengths. The C-centered
    # approximation therefore uses half of each measurement as its rest length.
    # Missing kernels, usually because the cross touches interlock or a
    # boundary, return None so the caller can keep the flat centroid length.
    if not _is_interior_cell(pattern, i, j):
        return None

    key = _kernel_key_from_pattern(pattern, i, j)
    if key is None:
        return None

    kernel_width, kernel_height = _load_stitch_kernels()[key]

    return float(kernel_width), float(kernel_height)


def get_reference_centroid_lengths():
    # The flat mesh is initialized in the same units as the measured jersey
    # kernel, so uniform jersey starts stress-free without target normalization.
    jersey_l, jersey_h = _load_stitch_kernels()[_JERSEY_KERNEL_KEY]
    return jersey_l, jersey_h
    # From Jim's swatches:
    int_w, int_h = 1.64, 1.64  # Interlock
    aj_w, aj_h = 1.58, 1.386666667  # Alternate Jersey
    j_w, j_h = 1.07, 1.266666667  # Jersey
    return int_w, int_h
    # return aj_w, aj_h
    # return j_w, j_h
    # return (int_w + aj_w + j_w)/3, (int_h + aj_h + j_h)/3
