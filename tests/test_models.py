"""Unit tests for analytical delay / reliability / workload models.

These are deterministic closed-form expressions; a regression here usually
means someone changed a constant in ``config.py`` or reordered the algebra.
"""

from __future__ import annotations

import math

import pytest

from config import (
    CHANNEL_GAIN,
    IPC,
    NOISE,
    NUM_CORES,
    OVERHEAD,
    SPEED_OF_LIGHT,
    TRANSMISSION_POWER,
)
from fog_node.fog_node import FogNode
from models.delay_model import (
    calculate_processing_time,
    calculate_service_rate,
    calculate_total_delay,
    calculate_transmission_time,
)
from models.reliability_model import calculate_total_reliability
from models.workload_model import calculate_workload
from utils.task import Task


@pytest.fixture
def node() -> FogNode:
    return FogNode(
        node_id=0,
        fog_cpu_clock_speed=2.5e9,
        distance=150,
        queue_length=5,
        link_failure_rate=0.01,
        node_failure_rate=0.005,
        bandwidth=1e9,
    )


@pytest.fixture
def task() -> Task:
    return Task(task_id=1, critical=True, size=1e6, cycles=1e9, arrival_time=0.0)


def test_processing_time_matches_formula(task, node):
    expected = task.cycles / node.fog_cpu_clock_speed
    assert calculate_processing_time(task, node) == pytest.approx(expected)


def test_transmission_time_matches_shannon_hartley(task, node):
    bitrate = node.bandwidth * math.log2(
        1 + (TRANSMISSION_POWER * CHANNEL_GAIN) / NOISE
    )
    expected = task.size / bitrate
    assert calculate_transmission_time(task, node) == pytest.approx(expected)


def test_total_delay_components_sum(task, node):
    bitrate = node.bandwidth * math.log2(
        1 + (TRANSMISSION_POWER * CHANNEL_GAIN) / NOISE
    )
    expected = (
        task.size / bitrate
        + task.cycles / node.fog_cpu_clock_speed
        + node.queue_length / calculate_service_rate(task, node)
        + node.distance / SPEED_OF_LIGHT
    )
    assert calculate_total_delay(task, node) == pytest.approx(expected)


def test_reliability_in_unit_interval(task, node):
    r = calculate_total_reliability(task, node)
    assert 0.0 < r <= 1.0


def test_reliability_decreases_with_failure_rate(task, node):
    base = calculate_total_reliability(task, node)
    node.link_failure_rate *= 10
    degraded = calculate_total_reliability(task, node)
    assert degraded < base


def test_workload_positive(task, node):
    w = calculate_workload(task, node)
    assert w > 0


def test_service_rate_uses_ipc_and_cores(task, node):
    expected = (node.fog_cpu_clock_speed * IPC * NUM_CORES) / (task.cycles + OVERHEAD)
    assert calculate_service_rate(task, node) == pytest.approx(expected)
