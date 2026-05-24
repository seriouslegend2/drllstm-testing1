"""Tests for the P1 simulator and simple baselines."""

from __future__ import annotations

import random

import pytest

from baselines.greedy_latency import GreedyLatencyScheduler
from baselines.random_sched import RandomScheduler
from baselines.round_robin import RoundRobinScheduler
from bench.metrics import allocation_entropy, jains_fairness, summarise
from bench.simulator import Simulator
from main import build_nodes, build_tasks


@pytest.fixture
def small_workload():
    nodes = build_nodes(4)
    rng = random.Random(123)
    tasks = build_tasks(40, rng)
    return nodes, tasks


def test_round_robin_balances_perfectly(small_workload):
    nodes, tasks = small_workload
    sim = Simulator(nodes)
    result = sim.run(RoundRobinScheduler(), tasks, seed=1)
    summary = summarise(result, num_nodes=len(nodes))
    # 40 tasks / 4 nodes = 10 each.
    assert summary["max_node_count"] == 10
    assert summary["min_node_count"] == 10
    assert summary["jains_fairness"] == pytest.approx(1.0)


def test_random_scheduler_is_deterministic_for_same_seed(small_workload):
    nodes, tasks = small_workload
    sim = Simulator(nodes)
    a = sim.run(RandomScheduler(), tasks, seed=42).assignments
    b = sim.run(RandomScheduler(), tasks, seed=42).assignments
    assert a == b


def test_greedy_latency_runs_and_produces_valid_records(small_workload):
    nodes, tasks = small_workload
    sim = Simulator(nodes)
    result = sim.run(GreedyLatencyScheduler(), tasks, seed=7)
    assert len(result.records) == len(tasks)
    for r in result.records:
        assert 0 <= r.node_id < len(nodes)
        assert r.wait_time >= 0
        assert r.service_time > 0
        assert r.completion_time >= r.start_time


def test_greedy_never_worse_than_random_on_latency(small_workload):
    """Greedy-min-completion should dominate Random on mean latency.

    Not a theorem (pathological workloads can invert it) but on our default
    synthetic stream with 40 tasks / 4 nodes the gap is reliable.
    """
    nodes, tasks = small_workload
    sim = Simulator(nodes)
    greedy = summarise(
        sim.run(GreedyLatencyScheduler(), tasks, 0), num_nodes=len(nodes)
    )
    rnd = summarise(sim.run(RandomScheduler(), tasks, 0), num_nodes=len(nodes))
    assert greedy["latency_mean"] <= rnd["latency_mean"]


def test_simulator_isolates_state_between_runs(small_workload):
    """Running scheduler A must not influence the nodes seen by B."""
    nodes, tasks = small_workload
    sim = Simulator(nodes)
    _ = sim.run(RoundRobinScheduler(), tasks, seed=1)
    # After one run the template must still be clean: queue_length values match
    # what main.build_nodes created.
    fresh = build_nodes(len(nodes))
    for original, template in zip(nodes, fresh):
        assert original.queue_length == template.queue_length


def test_jains_fairness_edge_cases():
    assert jains_fairness([10, 10, 10, 10]) == pytest.approx(1.0)
    assert jains_fairness([40, 0, 0, 0]) == pytest.approx(0.25)
    assert jains_fairness([0, 0, 0, 0]) == 0.0


def test_allocation_entropy_edge_cases():
    assert allocation_entropy([10, 10, 10, 10]) == pytest.approx(1.0)
    assert allocation_entropy([40, 0, 0, 0]) == pytest.approx(0.0)
