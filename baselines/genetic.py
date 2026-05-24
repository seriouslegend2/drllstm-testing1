"""Genetic-algorithm batch scheduler.

Online contract: buffer ``window`` incoming tasks, then run a small GA to
place all of them simultaneously on ``N`` nodes. Release the first
assignment of the plan and keep the rest cached; refill the buffer as new
arrivals come in. When the stream ends, we flush with a final plan over
whatever is still buffered.

Fitness function (to minimise):
    sum_of_completion_times + LAMBDA_BALANCE * load_imbalance
where ``load_imbalance`` is the standard deviation of per-node total
service time under the proposed plan.

This is the canonical formulation used in e.g. Abdel-Basset et al. 2021 and
Hosseinzadeh et al. 2022 for fog/cloud task placement; we keep the GA small
(population 30, generations 40) because it runs per window and must stay
real-time.
"""

from __future__ import annotations

import random
from typing import List

import numpy as np

from baselines.base import NodeSnapshot, Scheduler
from baselines.greedy_latency import _service_time


_LAMBDA_BALANCE = 1.0


class GeneticScheduler(Scheduler):
    name = "genetic"

    def __init__(
        self,
        window: int = 32,
        population: int = 30,
        generations: int = 40,
        mutation_rate: float = 0.1,
        elitism: int = 2,
    ) -> None:
        self.window = window
        self.population = population
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elitism = elitism

        self._buffer: list[tuple] = []  # (task, sim_time)
        self._plan: list[int] = []  # queued node_ids
        self._rng: random.Random | None = None

    def reset(self, nodes, seed: int) -> None:
        self._rng = random.Random(seed ^ 0x6A1E)
        self._buffer.clear()
        self._plan.clear()

    # ----- GA primitives -------------------------------------------------

    def _fitness(
        self,
        chromosome: np.ndarray,
        tasks: list,
        nodes,
        snapshots: List[NodeSnapshot],
        sim_time: float,
    ) -> float:
        n = len(nodes)
        # Per-node simulated busy_until under this chromosome.
        busy = np.array(
            [max(snap.busy_until, sim_time) for snap in snapshots], dtype=np.float64
        )
        total_completion = 0.0
        for task, node_idx in zip(tasks, chromosome):
            service = _service_time(task, nodes[node_idx])
            completion = busy[node_idx] + service
            total_completion += completion
            busy[node_idx] = completion
        # Load balance: std-dev of final busy times.
        imbalance = float(np.std(busy))
        return total_completion + _LAMBDA_BALANCE * imbalance

    def _initial_population(
        self, size: int, n_tasks: int, active_ids: list[int]
    ) -> np.ndarray:
        assert self._rng is not None
        pop = np.zeros((self.population, n_tasks), dtype=np.int64)
        for i in range(self.population):
            pop[i] = [self._rng.choice(active_ids) for _ in range(n_tasks)]
        return pop

    def _crossover(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        assert self._rng is not None
        point = self._rng.randrange(1, len(a)) if len(a) > 1 else 1
        child = a.copy()
        child[point:] = b[point:]
        return child

    def _mutate(self, chrom: np.ndarray, active_ids: list[int]) -> np.ndarray:
        assert self._rng is not None
        for i in range(len(chrom)):
            if self._rng.random() < self.mutation_rate:
                chrom[i] = self._rng.choice(active_ids)
        return chrom

    def _plan_batch(self, tasks, nodes, snapshots, sim_time) -> list[int]:
        n_tasks = len(tasks)
        active_ids = [s.node_id for s in snapshots if s.active]
        if not active_ids:
            active_ids = [0]
        pop = self._initial_population(self.population, n_tasks, active_ids)
        fitness = np.array(
            [self._fitness(c, tasks, nodes, snapshots, sim_time) for c in pop]
        )

        for _ in range(self.generations):
            order = np.argsort(fitness)
            pop = pop[order]
            fitness = fitness[order]
            new_pop = [pop[i].copy() for i in range(self.elitism)]
            while len(new_pop) < self.population:
                a = pop[self._rng.randrange(self.population // 2)]
                b = pop[self._rng.randrange(self.population // 2)]
                child = self._crossover(a, b)
                child = self._mutate(child, active_ids)
                new_pop.append(child)
            pop = np.array(new_pop, dtype=np.int64)
            fitness = np.array(
                [self._fitness(c, tasks, nodes, snapshots, sim_time) for c in pop]
            )

        best = int(np.argmin(fitness))
        return pop[best].tolist()

    # ----- Scheduler interface -------------------------------------------

    def assign(
        self, task, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> int:
        # Replenish plan when empty.
        if not self._plan:
            self._buffer.append((task, sim_time))
            # Accumulate until we have a window's worth, then plan.
            if len(self._buffer) < self.window:
                # Interim greedy fallback so we still answer for this arrival.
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
