"""Smoke tests for GA and Potential-Game batch schedulers.

These algorithms are heavier, so we keep the workload tiny and only assert
basic invariants (valid node_ids, plan consumed, no crashes). Quality
evaluation belongs in the full benchmark.
"""

from __future__ import annotations

import random

import pytest

from baselines.genetic import GeneticScheduler
from baselines.potential_game import PotentialGameScheduler
from bench.simulator import Simulator
from main import build_nodes, build_tasks


@pytest.fixture
def tiny_workload():
    nodes = build_nodes(5)
    rng = random.Random(7)
    tasks = build_tasks(50, rng)
    return nodes, tasks


def test_genetic_scheduler_produces_valid_assignments(tiny_workload):
    nodes, tasks = tiny_workload
    sim = Simulator(nodes)
    result = sim.run(
        GeneticScheduler(window=10, population=8, generations=5),
        tasks,
        seed=1,
    )
    assert len(result.assignments) == len(tasks)
    for node_id in result.assignments:
        assert 0 <= node_id < len(nodes)


def test_genetic_scheduler_is_deterministic(tiny_workload):
    nodes, tasks = tiny_workload
    sim = Simulator(nodes)
    a = sim.run(
        GeneticScheduler(window=10, population=8, generations=5), tasks, seed=3
    ).assignments
    b = sim.run(
        GeneticScheduler(window=10, population=8, generations=5), tasks, seed=3
    ).assignments
    assert a == b


def test_potential_game_produces_valid_assignments(tiny_workload):
    nodes, tasks = tiny_workload
    sim = Simulator(nodes)
    result = sim.run(
        PotentialGameScheduler(window=10, max_iterations=10),
        tasks,
        seed=2,
    )
    assert len(result.assignments) == len(tasks)
    for node_id in result.assignments:
        assert 0 <= node_id < len(nodes)


def test_potential_game_converges_under_max_iterations(tiny_workload):
    """Regression: runtime must be bounded (no infinite loops)."""
    import time as _time

    nodes, tasks = tiny_workload
    sim = Simulator(nodes)
    t0 = _time.time()
    sim.run(PotentialGameScheduler(window=10, max_iterations=5), tasks, seed=9)
    assert _time.time() - t0 < 10.0  # generous
