from .generator import DEFAULT_SHAPE_MARGIN, KnitoutGenerator
from .patterns import get_tag_size, validate_pixel_data

TESTING_CARRIER_PASS_INTERVAL = 2
TESTING_ALTERNATE_CARRIERS = ("7", "8")
TESTING_SETUP_ROWS_PER_CARRIER = 2


class KnitoutGeneratorTesting(KnitoutGenerator):
    def __init__(
        self,
        machine="SWGXYZ",
        knitout_gauge="15",
        carrier=None,
        carriers=None,
        bind_off=True,
        skip_bind_off=False,
        single_bed_interlock=False,
        shape_mask=None,
        shape_path=None,
        shape_margin=DEFAULT_SHAPE_MARGIN,
        testing_carriers=None,
        carrier_pass_interval=TESTING_CARRIER_PASS_INTERVAL,
    ):
        if testing_carriers is None:
            if carrier is None:
                testing_carriers = TESTING_ALTERNATE_CARRIERS
            else:
                carrier = str(carrier)
                alternate_carrier = (
                    TESTING_ALTERNATE_CARRIERS[1]
                    if carrier != TESTING_ALTERNATE_CARRIERS[1]
                    else TESTING_ALTERNATE_CARRIERS[0]
                )
                testing_carriers = (carrier, alternate_carrier)
        self.testing_carriers = tuple(str(carrier) for carrier in testing_carriers)
        if not self.testing_carriers:
            raise ValueError("testing_carriers must contain at least one carrier")
        self.carrier_pass_interval = int(carrier_pass_interval)
        if self.carrier_pass_interval < 1:
            raise ValueError("carrier_pass_interval must be at least 1")

        if carriers is None:
            carriers = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
        else:
            carriers = [str(carrier) for carrier in carriers]
        for carrier in self.testing_carriers:
            if carrier not in carriers:
                carriers.append(carrier)

        super().__init__(
            machine=machine,
            knitout_gauge=knitout_gauge,
            carrier=self.testing_carriers[0],
            carriers=carriers,
            bind_off=bind_off,
            skip_bind_off=skip_bind_off,
            single_bed_interlock=single_bed_interlock,
            shape_mask=shape_mask,
            shape_path=shape_path,
            shape_margin=shape_margin,
        )
        self.pass_index = 0
        self._hooked_testing_carriers = set()
        self._released_testing_carriers = set()
        self._removed_testing_carriers = set()

    def _ensure_carrier(self, carrier):
        if carrier not in self._hooked_testing_carriers:
            self.k.inhook(carrier)
            self._hooked_testing_carriers.add(carrier)

    def _begin_pass(self):
        carrier = self._carrier_for_pattern_pass(self.pass_index)
        self._ensure_carrier(carrier)
        self.pass_index += 1
        return carrier

    def _carrier_for_pattern_pass(self, pass_index):
        carrier_index = (pass_index // self.carrier_pass_interval) % len(
            self.testing_carriers
        )
        return self.testing_carriers[carrier_index]

    def _end_pass(self, carrier):
        if carrier not in self._released_testing_carriers:
            self.k.releasehook(carrier)
            self._released_testing_carriers.add(carrier)

    def _remove_testing_carrier(self, carrier):
        if carrier not in self._hooked_testing_carriers:
            return
        if carrier in self._removed_testing_carriers:
            return
        if carrier in self._released_testing_carriers:
            self.k.outhook(carrier)
        else:
            self.k.out(carrier)
        self._removed_testing_carriers.add(carrier)

    def _remove_inactive_testing_carriers(self, active_carrier):
        for carrier in self.testing_carriers:
            if carrier != active_carrier:
                self._remove_testing_carrier(carrier)

    def _cast_on_single_bed(self, bed, config):
        min_needle = config["min_needle"]
        max_needle = config["max_needle"]
        direction = config["direction"]

        if direction == "-":
            first_pass = list(range(max_needle, min_needle - 1, -2))
            second_pass = list(reversed(range(max_needle - 1, min_needle - 1, -2)))
        else:
            first_pass = list(range(min_needle, max_needle + 1, 2))
            second_pass = list(reversed(range(min_needle + 1, max_needle + 1, 2)))

        carrier = config["carrier"]
        self._ensure_carrier(carrier)
        for needle in first_pass:
            self.k.tuck(direction, f"{bed}{needle}", carrier)
        for needle in second_pass:
            self.k.tuck(self.p.change_direction(direction), f"{bed}{needle}", carrier)
        self._end_pass(carrier)
        self.k.track_row_state()

    def _second_testing_carrier(self):
        if len(self.testing_carriers) < 2:
            return self.carrier
        return self.testing_carriers[1]

    def _knit_full_row_pass(
        self, direction, min_needle, max_needle, every_needle, same_bed, carrier=None
    ):
        if carrier is None:
            carrier = self.carrier
        self._ensure_carrier(carrier)
        self.p.knit_row(
            self.k,
            direction,
            "f",
            min_needle,
            max_needle,
            every_needle,
            same_bed,
            carrier,
        )
        self._end_pass(carrier)

    def _knit_pattern_settling_pass(
        self,
        config,
        every_needle,
        same_bed,
        min_needle=None,
        max_needle=None,
    ):
        if min_needle is None:
            min_needle = config["min_needle"]
        if max_needle is None:
            max_needle = config["max_needle"]
        carrier = self._begin_pass()
        self.p.knit_row(
            self.k,
            config["direction"],
            "f",
            min_needle,
            max_needle,
            every_needle,
            same_bed,
            carrier,
        )
        self._end_pass(carrier)
        self.k.track_row_state()
        config["direction"] = self.p.change_direction(config["direction"])

    def _complete_testing_carrier_group(
        self,
        config,
        every_needle,
        same_bed,
        min_needle=None,
        max_needle=None,
    ):
        if self.pass_index == 0:
            return
        remaining_passes = (-self.pass_index) % self.carrier_pass_interval
        for _pass in range(remaining_passes):
            self._knit_pattern_settling_pass(
                config,
                every_needle,
                same_bed,
                min_needle,
                max_needle,
            )

    def _out_testing_carriers(self):
        for carrier in self.testing_carriers:
            self._remove_testing_carrier(carrier)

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
            "direction": "+",
            "bed": "f",
        }

        def every_needle(direction, needle):
            return needle - 1 if direction == "-" else needle + 1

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
        cast_on_config = dict(config)
        cast_on_config["min_needle"] = first_min_needle
        cast_on_config["max_needle"] = first_max_needle
        self._cast_on_single_bed("f", cast_on_config)
        for setup_carrier in (config["carrier"], self._second_testing_carrier()):
            for _row in range(TESTING_SETUP_ROWS_PER_CARRIER):
                self._knit_full_row_pass(
                    config["direction"],
                    first_min_needle,
                    first_max_needle,
                    every_needle,
                    same_bed,
                    carrier=setup_carrier,
                )
                config["direction"] = self.p.change_direction(config["direction"])
        self.p.xfer_all(self.k, "b", "f", 0)

        self.knit_pattern_rows(pattern, shape_plan, config)

        self._complete_testing_carrier_group(
            config,
            every_needle,
            same_bed,
            last_min_needle,
            last_max_needle,
        )
        self.p.xfer_all(self.k, "b", "f", 0)
        self._knit_full_row_pass(
            config["direction"],
            last_min_needle,
            last_max_needle,
            every_needle,
            same_bed,
        )
        config["direction"] = self.p.change_direction(config["direction"])
        if self.bind_off_enabled:
            carrier = config["carrier"]
            self._remove_inactive_testing_carriers(carrier)
            self._ensure_carrier(carrier)
            self.p.bind_off(
                self.k,
                config["direction"],
                "f",
                last_min_needle,
                last_max_needle,
                every_needle,
                carrier,
            )
            self._end_pass(carrier)
        else:
            self.k.comment("skip bind off; drop all active stitches")
        self._out_testing_carriers()
        self.k.drop_all()
        return self.k.get_knitout_text()

    def knit_pattern_row(
        self, pattern, row, width, config, active_cols, front_knit_cols
    ):
        interlock = self.single_bed_interlock or self.row_has_interlock(
            pattern, row, active_cols, front_knit_cols
        )
        knit_row = (
            self.knit_testing_interlock_row
            if interlock
            else self.knit_testing_plain_row
        )
        knit_row(pattern, row, width, config, active_cols, front_knit_cols)

    def knit_testing_plain_row(
        self,
        pattern,
        row,
        width,
        config,
        active_cols=None,
        front_knit_cols=None,
    ):
        if self.single_bed_interlock:
            self.knit_testing_interlock_row(
                pattern,
                row,
                width,
                config,
                active_cols,
                front_knit_cols,
            )
            return

        carrier = self._begin_pass()
        self.knit_plain_pass(
            pattern,
            row,
            width,
            config,
            carrier,
            active_cols,
            front_knit_cols,
        )
        self._end_pass(carrier)
        self.k.track_row_state()
        config["direction"] = self.p.change_direction(config["direction"])

    def knit_testing_interlock_row(
        self,
        pattern,
        row,
        width,
        config,
        active_cols=None,
        front_knit_cols=None,
    ):
        carrier = self._begin_pass()
        self.knit_interlock_pass(
            pattern,
            row,
            width,
            config,
            carrier,
            0,
            active_cols,
            front_knit_cols,
        )
        self._end_pass(carrier)

        self.k.track_row_state()
        config["direction"] = self.p.change_direction(config["direction"])

        carrier = self._begin_pass()
        self.knit_interlock_pass(
            pattern,
            row,
            width,
            config,
            carrier,
            1,
            active_cols,
            front_knit_cols,
        )
        self._end_pass(carrier)

        config["direction"] = self.p.change_direction(config["direction"])
        self.k.track_row_state()
