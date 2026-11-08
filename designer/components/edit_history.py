from collections import deque
from copy import deepcopy

import numpy as np

from .layer.constants import LAYERS


class EditHistory:
    def __init__(self):
        self.actions = deque(maxlen=5)
        self.redo_actions = deque(maxlen=5)
        self.pending = None

    def begin(self, state, layer):
        if self.pending is None:
            self.pending = (deepcopy(state), layer)

    def commit(self, state):
        if self.pending is None:
            return
        before, _ = self.pending
        changed = (before.height, before.width) != (state.height, state.width) or any(
            not np.array_equal(before.layer(name).buffer, state.layer(name).buffer)
            or before.layer(name).lines != state.layer(name).lines
            or before.layer(name).guides != state.layer(name).guides
            for name in LAYERS
        )
        if changed:
            self.actions.append(self.pending)
            self.redo_actions.clear()
        self.pending = None

    def clear(self):
        self.actions.clear()
        self.redo_actions.clear()
        self.pending = None

    def undo(self, state, layer):
        self.redo_actions.append((deepcopy(state), layer))
        return self.actions.pop()

    def redo(self, state, layer):
        self.actions.append((deepcopy(state), layer))
        return self.redo_actions.pop()
