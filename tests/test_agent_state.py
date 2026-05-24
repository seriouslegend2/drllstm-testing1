"""Tests for the DRL agent's state-representation bookkeeping.

We avoid exercising the PyTorch training path here (that's a P7 concern); we
verify dimensional invariants the hot path relies on.
"""

from __future__ import annotations

import numpy as np
import pytest

from fog_head.lstm_drl_agent import DRLAgent
from fog_node.fog_node import FogNode
from utils.task import Task


def _make_nodes(n: int = 10) -> list[FogNode]:
    return [
        FogNode(
            node_id=i,
            fog_cpu_clock_speed=2.5e9,
            distance=150 + 50 * i,
            queue_length=(i * 3) % 10,
            link_failure_rate=0.01,
            node_failure_rate=0.005,
            bandwidth=1e9,
        )
        for i in range(n)
    ]


def test_enhanced_state_has_expected_dim(tmp_path):
    nodes = _make_nodes(10)
    agent = DRLAgent(run_dir=str(tmp_path))
    state_space = [(1.0, 0.99, 0.5)] * len(nodes)
    agent.initialize_model(state_space, nodes)

    # base_dim=3, allocation=N, trend=N-1, temporal=2  ->  3 + 10 + 9 + 2 = 24
    assert agent.base_dim == 3
    expected_dim = 3 + len(nodes) + (len(nodes) - 1) + 2
    assert agent.enhanced_dim == expected_dim == 24

    enhanced = agent.update_state_representation(np.array([1.0, 0.99, 0.5]))
    assert enhanced.shape == (agent.enhanced_dim,)


def test_normalization_stats_have_correct_shape(tmp_path):
    nodes = _make_nodes(10)
    agent = DRLAgent(run_dir=str(tmp_path))
    state_space = [(1.0, 0.99, 0.5)] * len(nodes)
    agent.initialize_model(state_space, nodes)

    assert agent.running_mean.shape == (agent.enhanced_dim,)
    assert agent.running_var.shape == (agent.enhanced_dim,)


def test_allocation_entropy_bounds(tmp_path):
    nodes = _make_nodes(10)
    agent = DRLAgent(run_dir=str(tmp_path))
    agent.initialize_model([(1.0, 0.99, 0.5)] * len(nodes), nodes)

    # Empty history: function returns 1.0 by convention.
    assert agent.calculate_allocation_entropy() == pytest.approx(1.0)

    # Perfectly balanced -> normalized entropy == 1.0
    agent.allocation_history = list(range(10))
    assert agent.calculate_allocation_entropy() == pytest.approx(1.0, abs=1e-6)

    # Fully concentrated -> normalized entropy == 0.0
    agent.allocation_history = [3] * 50
    assert agent.calculate_allocation_entropy() == pytest.approx(0.0, abs=1e-6)


def test_csv_paths_routed_through_run_dir(tmp_path):
    agent = DRLAgent(run_dir=str(tmp_path))
    for p in (
        agent.q_values_csv_path,
        agent.task_allocation_csv_path,
        agent.loss_csv_path,
        agent.rewards_csv_path,
    ):
        assert p.startswith(str(tmp_path))
