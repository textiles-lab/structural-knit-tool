TAG_SIZE = 4


def get_tag_size():
    return max(1, int(TAG_SIZE))


def validate_pixel_data(pixel_data):
    if hasattr(pixel_data, "tolist"):
        pixel_data = pixel_data.tolist()
    if not pixel_data or not pixel_data[0]:
        raise ValueError("pixel data must be a non-empty 2D array")
    width = len(pixel_data[0])
    rows = []
    for row in pixel_data:
        if len(row) != width:
            raise ValueError("all pixel rows must have the same width")
        next_row = []
        for value in row:
            value = int(value)
            if value not in (0, 1, 2):
                raise ValueError("pixel values must be 0, 1, or 2")
            next_row.append(value)
        rows.append(next_row)
    return rows


class KnitoutPattern:
    def change_bed(self, bed):
        if bed == "b":
            return "f"
        if bed == "f":
            return "b"
        return bed

    def change_direction(self, direction):
        if direction == "-":
            return "+"
        if direction == "+":
            return "-"
        return direction

    def knit_row(
        self,
        machine,
        direction,
        bed,
        min_needle,
        max_needle,
        gage,
        bed_function,
        carrier,
    ):
        if direction == "-":
            needle = max_needle
            while needle >= min_needle:
                machine.knit("-", f"{bed_function(bed, needle)}{needle}", carrier)
                needle = gage(direction, needle)
        else:
            needle = min_needle
            while needle <= max_needle:
                machine.knit("+", f"{bed_function(bed, needle)}{needle}", carrier)
                needle = gage(direction, needle)

    def tuck_row(self, machine, direction, bed, min_needle, max_needle, gage, carrier):
        if direction == "-":
            needle = max_needle
            while needle >= min_needle:
                machine.tuck("-", f"{bed}{needle}", carrier)
                needle = gage(direction, needle)
        else:
            needle = min_needle
            while needle <= max_needle:
                machine.tuck("+", f"{bed}{needle}", carrier)
                needle = gage(direction, needle)

    def cast_on(self, machine, cast_on_type, bed, config, gage):
        carrier = config["carrier"]
        min_needle = config["min_needle"]
        max_needle = config["max_needle"]
        direction = config["direction"]

        if cast_on_type == "TUBULAR":
            self.tuck_row(
                machine, direction, bed, min_needle, max_needle, gage, carrier
            )
            self.tuck_row(
                machine,
                self.change_direction(direction),
                self.change_bed(bed),
                min_needle,
                max_needle,
                gage,
                carrier,
            )
            self.tuck_row(
                machine, direction, bed, min_needle, max_needle - 1, gage, carrier
            )
            self.tuck_row(
                machine,
                self.change_direction(direction),
                self.change_bed(bed),
                min_needle + 1,
                max_needle,
                gage,
                carrier,
            )
        else:
            if direction == "-":
                first_pass = list(range(max_needle, min_needle - 1, -2))
                second_pass = list(reversed(range(max_needle - 1, min_needle - 1, -2)))
            else:
                first_pass = list(range(min_needle, max_needle + 1, 2))
                second_pass = list(reversed(range(min_needle + 1, max_needle + 1, 2)))
            for needle in first_pass:
                machine.tuck(direction, f"{bed}{needle}", carrier)
            for needle in second_pass:
                machine.tuck(
                    self.change_direction(direction), f"{bed}{needle}", carrier
                )

        machine.track_row_state()

    def xfer_all(self, machine, from_bed, to_bed, rack):
        needles_to_xfer = sorted(machine.beds[from_bed].keys())
        if not needles_to_xfer:
            return
        if rack != 0:
            machine.rack(rack)
        for needle_num in needles_to_xfer:
            machine.xfer(f"{from_bed}{needle_num}", f"{to_bed}{needle_num}")
        if rack != 0:
            machine.rack(0)

    def bind_off(self, machine, direction, bed, min_needle, max_needle, gage, carrier):
        machine.comment("bind off start")
        tuck_every = 4
        tuck_counter = 0  # when this counts down to zero, do a tuck
        tucks_to_drop = []
        if direction == "-":
            needle = max_needle
            while needle >= min_needle:
                if needle == min_needle:
                    self.make_attached_tag_and_bind_off(
                        machine, direction, bed, needle, carrier
                    )
                    break
                # stack the current loop with the loop to its right:
                machine.xfer(f"{bed}{needle}", f"{self.change_bed(bed)}{needle}")
                bed = self.change_bed(bed)
                machine.rack(-1)
                machine.xfer(f"{bed}{needle}", f"{self.change_bed(bed)}{needle - 1}")
                # if the tuck counter demands it, put a tuck on the empty needle the loop was just on (to support the piece):
                if tuck_counter == 0:
                    machine.tuck(direction, f"{self.change_bed(bed)}{needle}", carrier)
                    tucks_to_drop.append(f"{self.change_bed(bed)}{needle}")
                    tuck_counter = tuck_every
                tuck_counter -= 1
                # knit through:
                machine.knit(direction, f"{self.change_bed(bed)}{needle - 1}", carrier)
                # get the carrier out of the way of the xfers for the next needle:
                machine.miss(direction, f"{self.change_bed(bed)}{needle - 2}", carrier)
                bed = self.change_bed(bed)
                machine.rack(0)
                needle = gage(direction, needle)
        else:
            needle = min_needle
            while needle <= max_needle:
                if needle == max_needle:
                    self.make_attached_tag_and_bind_off(
                        machine, direction, bed, needle, carrier
                    )
                    break
                # stack the current loop with the loop to its right:
                machine.xfer(f"{bed}{needle}", f"{self.change_bed(bed)}{needle}")
                bed = self.change_bed(bed)
                machine.rack(1)
                machine.xfer(f"{bed}{needle}", f"{self.change_bed(bed)}{needle + 1}")
                # if the tuck counter demands it, put a tuck on the empty needle the loop was just on (to support the piece):
                if tuck_counter == 0:
                    machine.tuck(direction, f"{self.change_bed(bed)}{needle}", carrier)
                    tucks_to_drop.append(f"{self.change_bed(bed)}{needle}")
                    tuck_counter = tuck_every
                tuck_counter -= 1
                # knit through:
                machine.knit(direction, f"{self.change_bed(bed)}{needle + 1}", carrier)
                # get the carrier out of the way of the xfers for the next needle:
                machine.miss(direction, f"{self.change_bed(bed)}{needle + 2}", carrier)
                bed = self.change_bed(bed)
                machine.rack(0)
                needle = gage(direction, needle)
        # NOT dropping, since outhook needs to happen before that (and outhook is done by caller)
        # if len(tucks_to_drop) > 0:
        #    machine.comment("drop held tucks")
        #    for n in tucks_to_drop:
        #        machine.drop(n)
        machine.comment("bind off end")

    def make_attached_tag_and_bind_off(self, machine, direction, bed, needle, carrier):
        tag_size = get_tag_size()
        if direction == "-":
            tag_min = needle - tag_size + 1
            tag_max = needle
        else:
            tag_min = needle
            tag_max = needle + tag_size - 1

        machine.comment("tag start")
        machine.comment("tag grow from final loop")
        patch_direction = self.grow_attached_tag(
            machine, direction, bed, needle, tag_size, carrier
        )

        machine.comment(f"tag {tag_size}x{tag_size} knit patch")
        for _row in range(tag_size):
            self.knit_attached_tag_row(
                machine, patch_direction, bed, tag_min, tag_max, carrier
            )
            patch_direction = self.change_direction(patch_direction)

        # NOT dropping, since outhook needs to happen before that (and outhook is done by caller)
        # machine.comment("drop tag")
        # self.drop_tag_range(machine, bed, tag_min, tag_max)
        machine.comment("tag end")

    def grow_attached_tag(self, machine, direction, bed, needle, tag_size, carrier):
        active_min = needle
        active_max = needle
        #'direction' is direction to make the tag in, relative to the needle
        #'grow_direction' is direction to make the next row in:
        grow_direction = self.change_direction(direction)

        while active_max - active_min + 1 < tag_size:
            if direction == "+":
                if grow_direction == "+":
                    for active_needle in range(active_min, active_max + 1):
                        machine.knit("+", f"{bed}{active_needle}", carrier)
                    active_max += 1
                    # skip tuck if have reached max size (avoid tuck/turn/knit problem):
                    if active_max - active_min + 1 < tag_size:
                        machine.tuck("+", f"{bed}{active_max}", carrier)
                else:
                    active_max += 1
                    machine.tuck("-", f"{bed}{active_max}", carrier)
                    for active_needle in range(active_max - 1, active_min - 1, -1):
                        machine.knit("-", f"{bed}{active_needle}", carrier)
            else:
                if grow_direction == "-":
                    for active_needle in range(active_max, active_min - 1, -1):
                        machine.knit("-", f"{bed}{active_needle}", carrier)
                    active_min -= 1
                    # skip tuck if have reached max size (avoid tuck/turn/knit problem):
                    if active_max - active_min + 1 < tag_size:
                        machine.tuck("-", f"{bed}{active_min}", carrier)
                else:
                    active_min -= 1
                    machine.tuck("+", f"{bed}{active_min}", carrier)
                    for active_needle in range(active_min + 1, active_max + 1):
                        machine.knit("+", f"{bed}{active_needle}", carrier)
            grow_direction = self.change_direction(grow_direction)

        return grow_direction

    def knit_attached_tag_row(
        self, machine, direction, bed, min_needle, max_needle, carrier
    ):
        if direction == "-":
            for needle in range(max_needle, min_needle - 1, -1):
                machine.knit("-", f"{bed}{needle}", carrier)
        else:
            for needle in range(min_needle, max_needle + 1):
                machine.knit("+", f"{bed}{needle}", carrier)

    def drop_tag_range(self, machine, bed, min_needle, max_needle):
        for needle in range(min_needle, max_needle + 1):
            machine.drop(f"{bed}{needle}")
