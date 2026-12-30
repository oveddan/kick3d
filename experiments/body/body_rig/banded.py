"""One least-squares step over all instants at once, numpy only.

Momentum's own sequence solver can hold neighbours together only by what changes from one instant
to the next, which flattens a kick. What is wanted is no change of SPEED, over three instants, and
the clocks of the views as unknowns. So Momentum gives the slopes, and they are put together here:
blocks for the pose of every instant and its two neighbours either way, and a border for what is
one value for the whole clip (the body's sizes, the clocks).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.float64]


class Sums:
    """The normal equations of misses that depend on a few instants and on the border."""

    def __init__(self, instants: int, size: int, border: int) -> None:
        self.blocks = np.zeros((3, instants, size, size))   # [apart, earlier instant]: later x
        #                                                     earlier
        self.pull = np.zeros((instants, size))
        self.side = np.zeros((instants, size, border))
        self.corner, self.corner_pull = np.zeros((border, border)), np.zeros(border)

    def step(self, damping: float) -> tuple[Numbers, Numbers]:
        """The step of every instant's pose (instants, size) and that of the border."""
        instants, size = self.pull.shape
        count = (instants + 1) // 2             # pairs of instants reach only the next pair
        double = 2 * size
        own = np.tile(np.eye(double), (count, 1, 1))
        below = np.zeros((count - 1, double, double))
        right = np.zeros((count, double, 1 + self.side.shape[-1]))
        values = np.concatenate([self.pull[..., None], self.side], -1)
        for instant in range(instants):
            pair, half = divmod(instant, 2)
            here = slice(half * size, (half + 1) * size)
            diagonal = self.blocks[0, instant]
            own[pair, here, here] = diagonal + np.diag(damping * np.diag(diagonal) + 1e-6)
            right[pair, here] = values[instant]
            for apart in (1, 2):
                if instant + apart < instants:
                    other, other_half = divmod(instant + apart, 2)
                    there = slice(other_half * size, (other_half + 1) * size)
                    block = self.blocks[apart, instant]
                    if other == pair:
                        own[pair, there, here], own[pair, here, there] = block, block.T
                    else:
                        below[pair, there, here] = block
        carried = []
        for pair in range(count):
            if pair:
                own[pair] -= below[pair - 1] @ carried[-1]
                right[pair] -= below[pair - 1] @ right[pair - 1]
            both = np.concatenate([right[pair], below[pair].T if pair < count - 1
                                   else np.zeros((double, 0))], 1)
            solved = np.linalg.solve(own[pair], both)
            right[pair] = solved[:, :right.shape[-1]]
            carried.append(solved[:, right.shape[-1]:])
        for pair in range(count - 2, -1, -1):
            right[pair] -= carried[pair] @ right[pair + 1]
        answer = right.reshape(count * 2, size, -1)[:instants]
        alone, through = answer[..., 0], answer[..., 1:]
        corner = (self.corner + damping * np.diag(np.diag(self.corner))
                  - np.einsum("tpa,tpb->ab", self.side, through))
        border = np.linalg.solve(corner, self.corner_pull
                                 - np.einsum("tpa,tp->a", self.side, alone))
        return alone - through @ border, border
