"""Potential-game / best-response batch scheduler.

Model each buffered task as a selfish player choosing a node to minimise its
own completion time. Iterate best-response updates until no player can
unilaterally improve (Nash equilibrium) or ``max_iterations`` is reached.
The game admits a potential function
    Phi = sum over nodes of (0.5 * load(node)^2)
so best-response dynamics converge to a pure Nash equilibrium in finite
time; this is the classic selfish-routing result of Monderer & Shapley 1996
and widely used for offloading games (e.g. Chen et al. 2016, Liu et al.
2021).

Interface matches ``GeneticScheduler`` for parity in the benchmark.
"""

from __future__ import annotations

import random
from typing import List

import numpy as np

from baselines.base import NodeSnapshot, Scheduler
from baselines.greedy_latency import _service_time


class PotentialGameScheduler(Scheduler):
    name = "potential_game"

    def __init__(self, window: int = 32, max_iterations: int = 50) -> None:
        self.window = window
        self.max_iterations = max_iterations
        self._buffer: list[tuple] = []
        self._plan: list[int] = []
        self._rng: random.Random | None = None

    def reset(self, nodes, seed: int) -> None:
        self._rng = random.Random(seed ^ 0x6A11)
        self._buffer.clear()
        self._plan.clear()

    def _plan_batch(
        self, tasks, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> list[int]:
        """Best-response iteration over ``tasks``."""
        assert self._rng is not None
        n_nodes = len(nodes)
        active_ids = [s.node_id for s in snapshots if s.active]
        if not active_ids:
            active_ids = [0]
        active_set = set(active_ids)

        # Initialise with greedy assignment (already mask-aware).
        assignments = np.array(
            [_greedy_pick(t, nodes, snapshots, sim_time) for t in tasks],
            dtype=np.int64,
        )
        # Precompute service times on every node (infinite for inactive).
        service = np.full((len(tasks), n_nodes), np.inf, dtype=np.float64)
        for i, t in enumerate(tasks):
            for j in active_set:
                service[i, j] = _service_time(t, nodes[j])

        def node_load(a: np.ndarray) -> np.ndarray:
            load = np.array(
                [max(snap.busy_until, sim_time) for snap in snapshots], dtype=np.float64
            )
            for idx, node_idx in enumerate(a):
                load[node_idx] += service[idx, node_idx]
            return load

        for _ in range(self.max_iterations):
            changed = False
            order = list(range(len(tasks)))
            self._rng.shuffle(order)
            for idx in order:
                load = node_load(assignments)
                current = assignments[idx]
                load[current] -= service[idx, current]
                etas = load + service[idx]
                best = int(np.argmin(etas))
                if best != current and best in active_set:
                    assignments[idx] = best
                    changed = True
            if not changed:
                break

        return assignments.tolist()

    def assign(
        self, task, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> int:
        if not self._plan:
            self._buffer.append((task, sim_time))
            if len(self._buffer) < self.window:
                return _greedy_pick(task, nodes, snapshots, sim_time)
            tasks_only = [t for t, _ in self._buffer]
            self._plan = self._plan_batch(tasks_only, nodes, snapshots, sim_time)
            self._buffer.clear()
        return self._plan.pop(0)


def _greedy_pick(task, nodes, snapshots, sim_time) -> int:
    best_id, best_eta = -1, float("inf")
    for node, snap in zip(nodes, snapshots):
        if not snap.active:
            continue
        start = max(snap.busy_until, sim_time)
        eta = start + _service_time(task, node)
        if eta < best_eta:
            best_eta, best_id = eta, snap.node_id
    return best_id if best_id >= 0 else 0
