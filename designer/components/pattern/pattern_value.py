# Stitch IDs, including fold values that only editable pattern lines can use.
from enum import IntEnum


class PatternValue(IntEnum):
    KNIT = 0
    INTERLOCK = 1
    PURL = 2
    MOUNTAIN = 3
    VALLEY = 4
