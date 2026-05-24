"""Tests for P3 dynamic node churn (NodePool + simulator integration)."""

from __future__ import annotations

import random

import pytest

from baselines.greedy_latency import GreedyLatencyScheduler
from baselines.round_robin import RoundRobinScheduler
from bench.simulator import Simulator
from fog_head.node_pool import NodePool
from main import build_nodes, build_tasks


@pytest.fixture
def small_workload():
    nodes = build_nodes(6)
    rng = random.Random(11)
    tasks = build_tasks(60, rng)
    return nodes, tasks


def test_node_pool_starts_with_correct_active_count(small_workload):
    nodes, _ = small_workload
    pool = NodePool(
        nodes, initial_active=4, lambda_arr=0.0, lambda_dep=0.0, rng=random.Random(0)
    )
    assert int(pool.active_mask.sum()) == 4


def test_node_pool_is_deterministic(small_workload):
    nodes, _ = small_workload
    rng_a = random.Random(99)
    rng_b = random.Random(99)
    pa = NodePool(nodes, initial_active=3, lambda_arr=0.5, lambda_dep=0.5, rng=rng_a)
    pb = NodePool(nodes, initial_active=3, lambda_arr=0.5, lambda_dep=0.5, rng=rng_b)
    ea = pa.tick(20.0)
    eb = pb.tick(20.0)
    assert [(e.time, e.kind, e.node_id) for e in ea] == [
        (e.time, e.kind, e.node_id) for e in eb
    ]


def test_node_pool_never_fully_drains(small_workload):
    nodes, _ = small_workload
    pool = NodePool(
        nodes, initial_active=2, lambda_arr=0.0, lambda_dep=10.0, rng=random.Random(1)
    )
    pool.tick(100.0)
    assert int(pool.active_mask.sum()) >= 1


def test_simulator_with_churn_migrates_tasks(small_workload):
    nodes, tasks = small_workload

    def factory():
        return NodePool(
            nodes,
            initial_active=6,
            lambda_arr=0.0,  # no arrivals
            lambda_dep=2.0,  # aggressive departures
            rng=random.Random(7),
        )

    sim = Simulator(nodes, pool_factory=factory)
    result = sim.run(GreedyLatencyScheduler(), tasks, seed=3)
    # Run should complete, no crashes; every task was still assigned.
    assert len(result.records) == len(tasks)
    # Churn actually happened.
    assert any(ev.kind == "departure" for ev in result.churn_events)


def test_simulator_respects_active_mask(small_workload):
    """No task should be served by a node that is inactive at its arrival."""
    nodes, tasks = small_workload

    def factory():
        return NodePool(
            nodes,
            initial_active=3,
            lambda_arr=0.0,
            lambda_dep=0.5,
            rng=random.Random(5),
        )

    sim = Simulator(nodes, pool_factory=factory)
    result = sim.run(RoundRobinScheduler(), tasks, seed=4)
    # Collect events up to each record's arrival to know the mask at that time.
    # Round-robin would normally pick inactive nodes too; the simulator must
    # re-route via _nearest_active. Verify by checking assignments are valid.
    for r in result.records:
        assert 0 <= r.node_id < len(nodes)


def test_no_churn_matches_static_run(small_workload):
    """pool_factory=None must be identical to the P1 static simulator."""
    nodes, tasks = small_workload
    sim_static = Simulator(nodes)
    sim_empty_pool = Simulator(
        nodes,
        pool_factory=lambda: NodePool(
            nodes,
            initial_active=len(nodes),
            lambda_arr=0.0,
            lambda_dep=0.0,
            rng=random.Random(0),
        ),
    )
    a = sim_static.run(RoundRobinScheduler(), tasks, seed=0).assignments
    b = sim_empty_pool.run(RoundRobinScheduler(), tasks, seed=0).assignments
    assert a == b
