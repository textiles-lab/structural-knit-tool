# Line selection belongs to the editor. The geometry itself stays in its layer.

from dataclasses import dataclass, field


@dataclass
class LineSelection:
    # Keep click order so the last selected line can drive the value/size controls.
    indices: list[int] = field(default_factory=list)

    @property
    def primary(self):
        return self.indices[-1] if self.indices else None

    def select_only(self, index):
        self.indices[:] = [] if index is None else [index]

    def add(self, index):
        # Clicking a member of the group makes it primary without losing the group.
        if index in self.indices:
            self.indices.remove(index)
        self.indices.append(index)

    def toggle(self, index):
        if index in self.indices:
            self.indices.remove(index)
        else:
            self.indices.append(index)
