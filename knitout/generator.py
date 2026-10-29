import numpy as np

from .language import KnittingStateTracker, KnitoutWriter
from .patterns import KnitoutPattern, get_tag_size, validate_pixel_data


DEFAULT_SHAPE_MARGIN = 2
MAX_SHAPE_MARGIN = 4
MAX_SHAPE_EDGE_DELTA = 2


def load_shape_mask_for_knitout(path):
    try:
        from simulator.mesh.pattern_io import load_shape_mask

        return load_shape_mask(path)
    except ImportError:
        from pathlib import Path

        from PIL import Image

        image_path = Path(path)
        if not image_path.exists():
            raise FileNotFoundError(f"Shape mask not found: {image_path}")
        image = Image.open(image_path).convert("RGBA")
        rgba = np.asarray(image, dtype=np.uint8)
        alpha = rgba[:, :, 3]
        if np.any(alpha < 255):
            return alpha > 0
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
        return gray < 250


class KnitoutGenerator:
    def __init__(
        self,
        machine="SWGXYZ",
        knitout_gauge="15",
        carrier="7",
        carriers=None,
        bind_off=True,
        skip_bind_off=False,
        single_bed_interlock=False,
        shape_mask=None,
        shape_path=None,
        shape_margin=DEFAULT_SHAPE_MARGIN,
    ):
        if carriers is None:
            carriers = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
        self.machine = machine
        self.knitout_gauge = knitout_gauge
        self.carrier = str(carrier)
        self.bind_off_enabled = bool(bind_off) and not bool(skip_bind_off)
        self.single_bed_interlock = bool(single_bed_interlock)
        self.shape_mask = shape_mask
        self.shape_path = shape_path
        self.shape_margin = self.validate_shape_margin(shape_margin)
        writer = KnitoutWriter({"carriers": carriers})
        self.k = KnittingStateTracker(writer)
        self.p = KnitoutPattern()

    def run_program(self, pixel_data):
        pattern = validate_pixel_data(pixel_data)
        width = len(pattern[0])
        shape_plan = self.shape_plan_for_pattern(pattern)
        min_needle = get_tag_size() if self.bind_off_enabled else 1
        config = {
            "carrier": self.carrier,
            "width": width,
            "min_needle": min_needle,
            "max_needle": min_needle + width - 1,
            "direction": "-",
            "bed": "f",
        }

        def every_needle(direction, needle):
            return needle - 1 if direction == "-" else needle + 1

        def alternating_tuck(direction, needle):
            return 2 * ((needle + 1) // 2) - 2 if direction == "-" else 2 * ((needle + 1) // 2) + 1

        def same_bed(bed, _needle):
            return bed

        first_min_needle, first_max_needle = self.active_needle_range(
            shape_plan,
            "first_active_cols",
            config,
        )
        last_min_needle, last_max_needle = self.active_needle_range(
            shape_plan,
            "last_active_cols",
            config,
        )

        self.k.add_header("Machine", self.machine)
        self.k.add_header("Gauge", self.knitout_gauge)
        self.k.inhook(config["carrier"])
        cast_on_config = dict(config)
        cast_on_config["min_needle"] = first_min_needle
        cast_on_config["max_needle"] = first_max_needle
        self.p.cast_on(self.k, "SINGLE-BED", "f", cast_on_config, alternating_tuck)
        self.k.releasehook(config["carrier"])
        self.p.knit_row(
            self.k,
            config["direction"],
            "f",
            first_min_needle,
            first_max_needle,
            every_needle,
            same_bed,
            config["carrier"]
        )
        config["direction"] = self.p.change_direction(config["direction"])
        self.p.knit_row(
            self.k,
            config["direction"],
            "f",
            first_min_needle,
            first_max_needle,
            every_needle,
            same_bed,
            config["carrier"]
        )
        config["direction"] = self.p.change_direction(config["direction"])
        self.p.xfer_all(self.k, "b", "f", 0)

        self.knit_pattern_rows(pattern, shape_plan, config)

        self.p.xfer_all(self.k, "b", "f", 0)
        self.k.track_row_state()
        self.p.knit_row(
            self.k,
            config["direction"],
            "f",
            last_min_needle,
            last_max_needle,
            every_needle,
            same_bed,
            config["carrier"]
        )
        config["direction"] = self.p.change_direction(config["direction"])
        if self.bind_off_enabled:
            self.p.bind_off(
                self.k,
                config["direction"],
                "f",
                last_min_needle,
                last_max_needle,
                every_needle,
                config["carrier"]
            )
        else:
            self.k.comment("skip bind off; drop all active stitches")
        self.k.outhook(config["carrier"])
        #these extended bounds passed to drop_all are here to try to drop any extra strands that extend past the end of the pattern:
        self.k.drop_all(
            thorough=True,
            min_needle=last_min_needle - 2,
            max_needle=last_max_needle + (3 if self.bind_off_enabled else 0) + 2
        )
        return self.k.get_knitout_text()

    def knit_pattern_rows(self, pattern, shape_plan, config):
        """Prepare, knit, and validate each active course for either generator."""
        width = len(pattern[0])
        for row in range(len(pattern)):
            active_cols = self.active_cols_for_row(shape_plan, row)
            if active_cols == []:
                continue
            front_knit_cols = self.front_knit_cols_for_row(shape_plan, row)
            self.apply_shape_changes(shape_plan, row, config)
            self.prepare_row_beds(
                pattern, row, width, config, active_cols, front_knit_cols
            )
            self.knit_pattern_row(
                pattern, row, width, config, active_cols, front_knit_cols
            )
            self.finish_shape_row(shape_plan, row, config)

    def knit_pattern_row(self, pattern, row, width, config, active_cols, front_knit_cols):
        interlock = self.single_bed_interlock or self.row_has_interlock(
            pattern, row, active_cols, front_knit_cols
        )
        knit_row = self.knit_interlock_row if interlock else self.knit_plain_row
        knit_row(
            pattern, row, width, config, config['carrier'], active_cols, front_knit_cols
        )

    def validate_shape_margin(self, shape_margin):
        shape_margin = int(shape_margin)
        if shape_margin < 0 or shape_margin > MAX_SHAPE_MARGIN:
            raise ValueError(
                f"shape_margin must be between 0 and {MAX_SHAPE_MARGIN}."
            )
        return shape_margin

    def shape_plan_for_pattern(self, pattern):
        shape_mask = self.shape_mask
        if shape_mask is None and self.shape_path:
            shape_mask = load_shape_mask_for_knitout(self.shape_path)
        if shape_mask is None:
            return None

        height = len(pattern)
        width = len(pattern[0])
        mask = np.asarray(shape_mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError("Shape mask must be a 2D array.")
        if mask.shape != (height, width):
            raise ValueError(
                "Pattern and shape mask dimensions must match; "
                f"pattern is {width} x {height}, "
                f"shape is {mask.shape[1]} x {mask.shape[0]}."
            )
        if not np.any(mask):
            raise ValueError("Shape mask has no active stitch pixels.")

        active_cols_by_row = []
        spans_by_row = []
        for row, row_mask in enumerate(mask):
            active_cols = [int(col) for col in np.flatnonzero(row_mask)]
            active_cols_by_row.append(active_cols)
            spans_by_row.append(None if not active_cols else (active_cols[0], active_cols[-1]))

        first_row = next(row for row, cols in enumerate(active_cols_by_row) if cols)
        last_row = max(row for row, cols in enumerate(active_cols_by_row) if cols)

        deltas_by_row = {}
        previous_span = None
        for row in range(first_row, last_row + 1):
            active_cols = active_cols_by_row[row]
            if not active_cols:
                raise ValueError(
                    f"Shape mask has an inactive row gap at row {row}; "
                    "shape-aware knitout requires continuous active rows."
                )
            expected_cols = list(range(active_cols[0], active_cols[-1] + 1))
            if active_cols != expected_cols:
                raise ValueError(
                    f"Shape mask row {row} has inactive holes; "
                    "shape-aware knitout currently supports one contiguous active run per row."
                )

            current_span = spans_by_row[row]
            if previous_span is not None:
                previous_start, previous_end = previous_span
                current_start, current_end = current_span
                if current_start > previous_end or current_end < previous_start:
                    raise ValueError(
                        f"Shape mask has separated active regions at row {row}; "
                        "consecutive active rows must overlap."
                    )
                left_delta = current_start - previous_start
                right_delta = current_end - previous_end
                if abs(left_delta) > MAX_SHAPE_EDGE_DELTA:
                    raise ValueError(
                        f"Shape mask edge change at row {row} exceeds "
                        f"{MAX_SHAPE_EDGE_DELTA} stitches on the left edge; "
                        f"previous start is {previous_start}, current start is {current_start}."
                    )
                if abs(right_delta) > MAX_SHAPE_EDGE_DELTA:
                    raise ValueError(
                        f"Shape mask edge change at row {row} exceeds "
                        f"{MAX_SHAPE_EDGE_DELTA} stitches on the right edge; "
                        f"previous end is {previous_end}, current end is {current_end}."
                    )
                deltas_by_row[row] = (left_delta, right_delta)
            previous_span = current_span

        operations_by_row = self.shape_operations_by_row(spans_by_row, deltas_by_row)
        front_knit_cols_by_row = self.front_knit_cols_by_row(
            spans_by_row,
            operations_by_row,
        )

        return {
            "active_cols_by_row": active_cols_by_row,
            "operations_by_row": operations_by_row,
            "front_knit_cols_by_row": front_knit_cols_by_row,
            "first_active_cols": active_cols_by_row[first_row],
            "last_active_cols": active_cols_by_row[last_row],
        }

    def active_needle_range(self, shape_plan, cols_key, config):
        if shape_plan is None:
            return config["min_needle"], config["max_needle"]
        active_cols = shape_plan[cols_key]
        return (
            config["min_needle"] + active_cols[0],
            config["min_needle"] + active_cols[-1],
        )

    def active_cols_for_row(self, shape_plan, row):
        if shape_plan is None:
            return None
        return shape_plan["active_cols_by_row"][row]

    def shape_error(self, row, edge, message):
        raise ValueError(f"Unsafe shaping at row {row} on the {edge} edge: {message}")

    def shape_operations_by_row(self, spans_by_row, deltas_by_row):
        operations_by_row = {}
        for row, delta in deltas_by_row.items():
            previous_start, previous_end = spans_by_row[row - 1]
            current_start, current_end = spans_by_row[row]
            operations = []
            for edge, edge_delta in zip(('left', 'right'), delta):
                count = abs(edge_delta)
                if not count:
                    continue
                decrease = edge_delta > 0 if edge == 'left' else edge_delta < 0
                increase = not decrease
                width = (
                    current_end - current_start + 1
                    if decrease else previous_end - previous_start + 1
                )
                band_width = min(count + self.shape_margin, width)
                if band_width < count:
                    self.shape_error(
                        row,
                        edge,
                        "insufficient stitches for distinct shaping needles."
                    )
                sources = list(
                    range(previous_start, previous_start + band_width)
                    if edge == "left"
                    else range(previous_end - band_width + 1, previous_end + 1)
                )
                shift = count if edge == "left" else -count
                if increase:
                    shift = -shift
                moves = [(source, source + shift) for source in sources]
                splits = []
                if increase:
                    # The innermost moved stitches donate their old loops into
                    # the openings, while splits knit new loops on the donors.
                    inner_sources = sources[-count:] if edge == "left" else sources[:count]
                    splits = [(source + shift, source) for source in inner_sources]
                operations.append({"edge": edge, "moves": moves, "splits": splits})
            operations_by_row[row] = operations
        return operations_by_row

    def front_knit_cols_by_row(self, spans_by_row, operations_by_row):
        borders = {}
        for row, span in enumerate(spans_by_row):
            if span is None:
                continue
            start, end = span
            band_width = min(self.shape_margin + 1, end - start + 1)
            borders[row] = set(range(start, start + band_width)) | set(
                range(end - band_width + 1, end + 1)
            )

        for row, operations in operations_by_row.items():
            previous_start, previous_end = spans_by_row[row - 1]
            for operation in operations:
                footprint = {col for move in operation["moves"] for col in move}
                footprint.update(col for split in operation["splits"] for col in split)
                borders[row - 1].update(
                    col for col in footprint if previous_start <= col <= previous_end
                )
                start, end = spans_by_row[row]
                borders[row].update(col for col in footprint if start <= col <= end)
        return borders

    def front_knit_cols_for_row(self, shape_plan, row):
        if shape_plan is None:
            return set()
        return shape_plan["front_knit_cols_by_row"].get(row, set())

    def effective_stitch_type(self, pattern, row, col, front_knit_cols=None):
        if front_knit_cols and col in front_knit_cols:
            return 0
        return pattern[row][col]

    def row_has_interlock(self, pattern, row, active_cols=None, front_knit_cols=None):
        if active_cols is None:
            active_cols = range(len(pattern[row]))
        return any(
            self.effective_stitch_type(pattern, row, col, front_knit_cols) == 1
            for col in active_cols
        )

    def active_beds_for_needle(self, needle_num):
        return [
            bed
            for bed in ("f", "b")
            if needle_num in self.k.beds.get(bed, {})
        ]

    def move_loop_to_bed(self, needle_num, target_bed):
        source_beds = self.active_beds_for_needle(needle_num)
        for source_bed in source_beds:
            if source_bed != target_bed:
                self.k.xfer(f"{source_bed}{needle_num}", f"{target_bed}{needle_num}")

    def preflight_shape_operations(self, shape_plan, row, config, operations):
        """Check the entire transfer batch before emitting any shaping operations."""
        min_needle = config["min_needle"]
        occupied_cols = {
            needle - min_needle for bed in self.k.beds.values() for needle in bed
        }
        held = {
            col: sum(self.k.get_loop_count(f"{bed}{min_needle + col}") for bed in ("f", "b"))
            for col in occupied_cols
        }
        sources = {}
        for operation in operations:
            edge = operation["edge"]
            for source, target in operation["moves"]:
                if source in sources:
                    self.shape_error(
                        row,
                        edge,
                        f"transfer source column {source} is reused by both edges."
                    )
                if held.get(source, 0) != 1:
                    self.shape_error(
                        row,
                        edge,
                        f"source column {source} must hold one prepared loop."
                    )
                if target not in shape_plan["active_cols_by_row"][row]:
                    self.shape_error(
                        row,
                        edge,
                        f"transfer target column {target} is outside the active span."
                    )
                sources[source] = held[source]

        # Stage all sources before depositing either edge's loops. This permits
        # destinations that are themselves sources on the other edge.
        for source in sources:
            del held[source]
        for operation in operations:
            for source, target in operation["moves"]:
                held[target] = held.get(target, 0) + sources[source]
                if held[target] > 2:
                    self.shape_error(
                        row, operation["edge"],
                        f"column {target} would hold {held[target]} loops; maximum is two.",
                    )

        donors = set()
        holes = set()
        for operation in operations:
            for donor, hole in operation["splits"]:
                if donor in donors or hole in holes or held.get(donor, 0) != 1:
                    self.shape_error(
                        row,
                        operation["edge"],
                        "insufficient distinct single-loop split donors."
                    )
                if held.get(hole, 0):
                    self.shape_error(
                        row,
                        operation["edge"],
                        f"increase opening at column {hole} is occupied."
                    )
                donors.add(donor)
                holes.add(hole)
        if donors & holes:
            self.shape_error(row, "left/right", "split donors overlap increase openings.")
        if set(held) | holes != set(shape_plan["active_cols_by_row"][row]):
            self.shape_error(
                row,
                "left/right",
                "transfers would lose edge loops or leave unfilled stitches."
            )

    def apply_shape_changes(self, shape_plan, row, config):
        config["shape_splits"] = {}
        config["shape_holes"] = set()
        if shape_plan is None:
            return
        self.k.comment(f"shape row {row} start")
        operations = shape_plan["operations_by_row"].get(row, [])
        if not operations:
            return
        self.preflight_shape_operations(shape_plan, row, config, operations)
        min_needle = config["min_needle"]
        footprint = {col for operation in operations for move in operation["moves"] for col in move}
        for col in sorted(footprint):
            self.move_loop_to_bed(min_needle + col, "f")
        for operation in operations:
            for source, _target in operation["moves"]:
                needle = min_needle + source
                self.k.xfer(f"f{needle}", f"b{needle}")
        for operation in operations:
            moves = operation["moves"]
            self.k.rack(moves[0][1] - moves[0][0])
            for source, target in moves:
                self.k.xfer(f"b{min_needle + source}", f"f{min_needle + target}")
            self.k.rack(0)
            for donor, hole in operation["splits"]:
                config["shape_splits"][donor] = (hole, operation["edge"])
                config["shape_holes"].add(hole)

    def knit_pattern_stitch(self, config, col, bed, carrier):
        if col in config.get("shape_holes", set()):
            return
        needle = config["min_needle"] + col
        split = config.get("shape_splits", {}).pop(col, None)
        if split is None:
            self.k.knit(config["direction"], f"{bed}{needle}", carrier)
            return
        hole, _edge = split
        self.k.split(config["direction"], f"f{needle}", f"b{needle}", carrier)
        self.k.rack(hole - col)
        self.k.xfer(f"b{needle}", f"f{config['min_needle'] + hole}")
        self.k.rack(0)

    def finish_shape_row(self, shape_plan, row, config):
        if shape_plan is None:
            return
        if config["shape_splits"]:
            _donor, (_hole, edge) = next(iter(config["shape_splits"].items()))
            self.shape_error(row, edge, "a split donor was not knitted during the course.")
        min_needle = config["min_needle"]
        occupied = {needle - min_needle for bed in self.k.beds.values() for needle in bed}
        if occupied != set(shape_plan["active_cols_by_row"][row]):
            self.shape_error(
                row,
                "left/right",
                "the completed course does not match its active span."
            )
        for col in self.front_knit_cols_for_row(shape_plan, row):
            needle = min_needle + col
            if self.k.get_loop_count(f"f{needle}") != 1 or self.k.get_loop_count(f"b{needle}"):
                self.shape_error(
                    row,
                    "left/right",
                    f"border column {col} must finish with one front loop."
                )
        self.k.comment(f"shape row {row} end")

    def prepare_row_beds(
        self,
        pattern,
        row,
        width,
        config,
        active_cols=None,
        front_knit_cols=None,
    ):
        for col in self.get_row_cols(width, "+", active_cols):
            stitch_type = self.effective_stitch_type(
                pattern,
                row,
                col,
                front_knit_cols,
            )
            if stitch_type in (0, 2):
                target_bed = self.get_jersey_bed(stitch_type)
                needle_num = config["min_needle"] + col
                opposite_needle = f"{'b' if target_bed == 'f' else 'f'}{needle_num}"
                if opposite_needle in self.k.get_active_stitches():
                    self.k.xfer(opposite_needle, f"{target_bed}{needle_num}")

    def knit_plain_row(
        self,
        pattern,
        row,
        width,
        config,
        carrier,
        active_cols=None,
        front_knit_cols=None,
    ):
        assert not self.single_bed_interlock

        self.knit_plain_pass(
            pattern,
            row,
            width,
            config,
            carrier,
            active_cols,
            front_knit_cols,
        )
        self.k.track_row_state()
        config["direction"] = self.p.change_direction(config["direction"])

    def knit_plain_pass(
        self,
        pattern,
        row,
        width,
        config,
        carrier,
        active_cols=None,
        front_knit_cols=None,
    ):
        cols = self.get_row_cols(width, config["direction"], active_cols)
        for col in cols:
            stitch_type = self.effective_stitch_type(
                pattern,
                row,
                col,
                front_knit_cols,
            )
            target_bed = self.get_jersey_bed(stitch_type)
            self.knit_pattern_stitch(config, col, target_bed, carrier)

    def knit_interlock_row(
        self, pattern, row, width, config, carrier, active_cols=None, front_knit_cols=None
    ):
        for step in (0, 1):
            self.knit_interlock_pass(
                pattern, row, width, config, carrier, step, active_cols, front_knit_cols
            )
            self.k.track_row_state()
            config['direction'] = self.p.change_direction(config['direction'])

    def knit_interlock_pass(
        self, pattern, row, width, config, carrier, step,
        active_cols=None, front_knit_cols=None,
    ):
        cols = self.get_row_cols(width, config['direction'], active_cols)
        for col in cols:
            stitch_type = self.effective_stitch_type(pattern, row, col, front_knit_cols)
            interlock_bed = self.get_interlock_bed(1, col, step)
            target_bed = self.get_jersey_bed(stitch_type) if stitch_type in (0, 2) else interlock_bed
            if target_bed == interlock_bed:
                self.knit_pattern_stitch(config, col, target_bed, carrier)
            elif col == cols[0] or col == cols[-1]:
                # Miss at the ends to avoid kickbacks on the inactive parity.
                needle = config['min_needle'] + col
                self.k.miss(config['direction'], f'{target_bed}{needle}', carrier)

    def get_row_cols(self, width, direction, active_cols=None):
        if active_cols is not None:
            cols = list(active_cols)
            if direction == "-":
                cols.reverse()
            return cols
        if direction == "-":
            return range(width - 1, -1, -1)
        return range(width)

    def get_interlock_bed(self, stitch_type, col, step):
        assert stitch_type == 1
        assert step in (0,1)
        return "f" if step == col % 2 else "b"

    def get_jersey_bed(self, stitch_type):
        assert stitch_type in (0,2)
        if stitch_type == 0: return "f"
        if stitch_type == 2: return "b"
