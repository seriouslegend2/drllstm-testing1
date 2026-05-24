"""Round-robin scheduler: perfectly balanced allocation, no state awareness.

Assigns tasks to nodes in cyclic order (node 0, 1, ..., N-1, 0, ...). Strong
baseline for Jain's fairness index but ignores latency / reliability.
"""

from __future__ import annotations

from typing import List

from baselines.base import NodeSnapshot, Scheduler


class RoundRobinScheduler(Scheduler):
    name = "round_robin"

    def __init__(self) -> None:
        self._cursor = 0

    def reset(self, nodes, seed: int) -> None:
        self._cursor = 0

    def assign(
        self, task, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> int:
        # Skip inactive nodes (P3). Advance the cursor until we land on one
        # that is currently active; if none are active, fall back to node 0.
        n = len(nodes)
        for _ in range(n):
            node_id = self._cursor % n
            self._cursor += 1
            if snapshots[node_id].active:
                return node_id
        return 0
