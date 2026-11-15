class KnitoutWriter:
    def __init__(self, config):
        self.commands = []
        self.headers = {}
        self.config = config
        self.config["active_loops_by_row"] = []

    def add_header(self, key, value):
        self.headers[key] = value

    def add_command(self, name, args):
        self.commands.append(f"{name} {' '.join(str(arg) for arg in args)}")

    def comment(self, text):
        self.commands.append(f";{text}")

    def inhook(self, carrier):
        self.add_command("inhook", [carrier])

    def outhook(self, carrier):
        self.add_command("outhook", [carrier])

    def out(self, carrier):
        self.add_command("out", [carrier])

    def releasehook(self, carrier):
        self.add_command("releasehook", [carrier])

    def tuck(self, direction, needle, carrier):
        self.add_command("tuck", [direction, needle, carrier])

    def knit(self, direction, needle, carrier):
        self.add_command("knit", [direction, needle, carrier])

    def miss(self, direction, needle, carrier):
        self.add_command("miss", [direction, needle, carrier])

    def xfer(self, from_needle, to_needle):
        self.add_command("xfer", [from_needle, to_needle])

    def rack(self, value):
        self.add_command("rack", [value])

    def drop(self, needle):
        self.add_command("drop", [needle])

    def split(self, direction, from_needle, to_needle, carrier):
        self.add_command("split", [direction, from_needle, to_needle, carrier])

    def get_knitout_text(self):
        text = ";!knitout-2\n"
        for key, value in self.headers.items():
            text += f";;{key}: {value}\n"
        carriers = self.config.get("carriers", [])
        if carriers:
            text += f";;Carriers: {' '.join(str(carrier) for carrier in carriers)}\n"
        text += "\n".join(self.commands)
        return text


class KnittingStateTracker:
    def __init__(self, writer):
        self.writer = writer
        self.beds = {"f": {}, "b": {}}

    def _parse_needle(self, needle):
        return needle[0], int(needle[1:])

    def _update_needle(self, needle, carrier, loop_count=1):
        bed, number = self._parse_needle(needle)
        if bed in self.beds:
            self.beds[bed][number] = {"carrier": carrier, "loop_count": loop_count}

    def get_loop_count(self, needle):
        bed, number = self._parse_needle(needle)
        return self.beds[bed].get(number, {}).get("loop_count", 0)

    def _remove_needle(self, needle):
        bed, number = self._parse_needle(needle)
        if bed in self.beds and number in self.beds[bed]:
            del self.beds[bed][number]
            return True
        return False

    def drop_all(
        self, thorough=False, min_needle=float("inf"), max_needle=-float("inf")
    ):
        for bed, needles in self.beds.items():
            for needle_num in needles:
                min_needle = min(min_needle, needle_num)
                max_needle = max(max_needle, needle_num)

        for needle in list(self.get_active_stitches()):
            self.drop(needle)

        # run a few more passes of drops, just in case:
        if thorough and min_needle <= max_needle:
            for n in range(min_needle, max_needle + 1, 1):
                self.drop(f"f{n}")
            for n in range(min_needle, max_needle + 1, 1):
                self.drop(f"b{n}")
            self.rack(0.25)
            for n in range(min_needle, max_needle + 1, 1):
                self.drop(f"f{n}")
                self.drop(f"b{n}")
            self.rack(0)
            for n in range(min_needle, max_needle + 1, 1):
                self.drop(f"f{n}")
            for n in range(min_needle, max_needle + 1, 1):
                self.drop(f"b{n}")

    def track_row_state(self):
        self.writer.config["active_loops_by_row"].append(self.get_active_stitches())

    def tuck(self, direction, needle, carrier):
        self.writer.tuck(direction, needle, carrier)
        self._update_needle(needle, carrier, self.get_loop_count(needle) + 1)

    def knit(self, direction, needle, carrier):
        self.writer.knit(direction, needle, carrier)
        self._update_needle(needle, carrier)

    def miss(self, direction, needle, carrier):
        self.writer.miss(direction, needle, carrier)
        # doesn't make a loop, so don't do any _update_needle

    def drop(self, needle):
        self.writer.drop(needle)
        self._remove_needle(needle)

    def comment(self, text):
        self.writer.comment(text)

    def rack(self, value):
        self.writer.rack(value)

    def xfer(self, from_needle, to_needle):
        self.writer.xfer(from_needle, to_needle)
        from_bed, from_number = self._parse_needle(from_needle)
        stitch = self.beds[from_bed].get(from_number)
        if stitch:
            loop_count = self.get_loop_count(to_needle) + stitch["loop_count"]
            self._remove_needle(from_needle)
            self._update_needle(to_needle, stitch["carrier"], loop_count)

    def split(self, direction, from_needle, to_needle, carrier):
        self.writer.split(direction, from_needle, to_needle, carrier)
        from_bed, from_number = self._parse_needle(from_needle)
        stitch = self.beds[from_bed].get(from_number)
        if stitch:
            self._update_needle(
                to_needle,
                stitch["carrier"],
                self.get_loop_count(to_needle) + stitch["loop_count"],
            )
        self._update_needle(from_needle, carrier)

    def inhook(self, carrier):
        self.writer.inhook(carrier)

    def releasehook(self, carrier):
        self.writer.releasehook(carrier)

    def outhook(self, carrier):
        self.writer.outhook(carrier)

    def out(self, carrier):
        self.writer.out(carrier)

    def add_header(self, key, value):
        self.writer.add_header(key, value)

    def get_knitout_text(self):
        return self.writer.get_knitout_text()

    def get_active_stitches(self):
        active = []
        for bed, needles in self.beds.items():
            for needle_num in needles:
                active.append(f"{bed}{needle_num}")
        return sorted(active, key=lambda needle: self._parse_needle(needle)[1])
