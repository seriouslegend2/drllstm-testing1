"""Random scheduler: picks a node uniformly at random.

Lower bound on any reasonable scheduler; any strategy worse than this is
actively harmful. Uses its own seeded RNG so sweeps are reproducible and its
coin flips do not drift when other baselines consume random numbers from
the global RNG.
"""

from __future__ import annotations

import random
from typing import List

from baselines.base import NodeSnapshot, Scheduler


class RandomScheduler(Scheduler):
    name = "random"

    def __init__(self) -> None:
        self._rng: random.Random | None = None

    def reset(self, nodes, seed: int) -> None:
        self._rng = random.Random(seed ^ 0xA11CE)

    def assign(
        self, task, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> int:
        assert self._rng is not None, "reset() must be called before assign()"
        active = [s.node_id for s in snapshots if s.active]
        if not active:
            return 0
        return self._rng.choice(active)
