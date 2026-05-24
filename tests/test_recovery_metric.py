"""Tests for the TTR (time-to-recover) metric and ablation flags (P9)."""

from __future__ import annotations

import random

import pytest

from baselines.drl_adapter import DRLScheduler
from bench.metrics import time_to_recover
from bench.simulator import RunResult
from baselines.base import CompletionRecord
from fog_head.node_pool import ChurnEvent, NodePool
from main import build_nodes


def _synthetic_result(
    pre_latency: float,
    post_latency: float,
    recover_at: float,
    n_tasks: int = 200,
    departure_time: float = 100.0,
) -> RunResult:
    """Synthesize a RunResult with a known latency step + recovery time.

    Arrivals are 1 task/s. Latency is ``pre_latency`` until ``departure_time``,
    spikes to ``post_latency`` between ``departure_time`` and ``recover_at``,
    then returns to ``pre_latency`` after ``recover_at``.
    """
    res = RunResult(scheduler="synthetic")
    for i in range(n_tasks):
        arr = float(i)
        if arr < departure_time or arr >= recover_at:
            lat = pre_latency
        else:
            lat = post_latency
        res.records.append(
            CompletionRecord(
                task_id=i,
                node_id=0,
                arrival_time=arr,
                start_time=arr,
                completion_time=arr + lat,
                wait_time=0.0,
                service_time=lat,
                missed_deadline=False,
            )
        )
        res.assignments.append(0)
    res.churn_events.append(
        ChurnEvent(time=departure_time, kind="departure", node_id=3, migrated_tasks=2)
    )
    return res


def test_ttr_recovers_within_expected_window():
    res = _synthetic_result(pre_latency=10.0, post_latency=30.0, recover_at=160.0)
    out = time_to_recover(
        res,
        baseline_window=60.0,
        recover_window=30.0,
        recover_step=5.0,
        tol=0.10,
        debounce=2,
    )
    assert len(out) == 1
    ev = out[0]
    assert ev["censored"] == 0
    assert ev["baseline_latency"] == pytest.approx(10.0)
    # Recovery starts at t=160; full window of post-recovery samples is
    # available by t=190; debounce=2 -> first satisfying window-end at t=195.
    assert 25.0 <= ev["ttr"] <= 110.0


def test_ttr_censored_when_never_recovers():
    # Latency stays elevated forever.
    res = _synthetic_result(
        pre_latency=10.0, post_latency=30.0, recover_at=10_000.0, n_tasks=200
    )
    out = time_to_recover(res)
    assert len(out) == 1
    assert out[0]["censored"] == 1
    assert out[0]["ttr"] != out[0]["ttr"]  # NaN


def test_ttr_skips_events_without_baseline():
    # Departure at t=10 with baseline_window=60 -> not enough history.
    res = _synthetic_result(
        pre_latency=10.0, post_latency=30.0, recover_at=200.0, departure_time=10.0
    )
    out = time_to_recover(res, baseline_window=60.0)
    assert out == []


def test_ttr_handles_no_events():
    res = RunResult(scheduler="empty")
    res.records.append(
        CompletionRecord(
            task_id=0,
            node_id=0,
            arrival_time=0.0,
            start_time=0.0,
            completion_time=1.0,
            wait_time=0.0,
            service_time=1.0,
            missed_deadline=False,
        )
    )
    assert time_to_recover(res) == []


# ----------------------------------------------------------------------
# Ablation flag matrix
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "use_lstm,use_art",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_drl_agent_boots_with_all_ablation_flags(use_lstm, use_art, tmp_path):
    """All four cells of the 2x2 ablation grid must construct + schedule."""
    from utils.task import Task

    nodes = build_nodes(4)
    sched = DRLScheduler(
        run_dir=str(tmp_path),
        use_lstm=use_lstm,
        use_art=use_art,
        name=f"drl_lstm{use_lstm}_art{use_art}",
    )
    sched.reset(nodes, seed=0)
    assert sched.agent is not None
    assert sched.agent.use_lstm is use_lstm
    assert sched.agent.use_art is use_art
    # ART/buckets sanity.
    expected_buckets = 32 if use_art else 1
    assert sched.agent.art_m_max == expected_buckets
    # Smoke-test that the agent actually picks a node.
    rng = random.Random(0)
    from baselines.base import NodeSnapshot
    from main import build_tasks

    snaps = [
        NodeSnapshot(
            node_id=i,
            cpu_clock_speed=n.fog_cpu_clock_speed,
            distance=n.distance,
            bandwidth=n.bandwidth,
            link_failure_rate=n.link_failure_rate,
            node_failure_rate=n.node_failure_rate,
            busy_until=0.0,
            queue_depth=0,
            assignments_so_far=0,
            active=True,
        )
        for i, n in enumerate(nodes)
    ]
    task = build_tasks(1, rng)[0]
    chosen = sched.assign(task, nodes, snaps, sim_time=0.0)
    assert 0 <= chosen < 4


def test_node_pool_from_schedule_replays_events():
    nodes = build_nodes(5)
    events = [
        ChurnEvent(time=10.0, kind="departure", node_id=2),
        ChurnEvent(time=25.0, kind="arrival", node_id=2),
        ChurnEvent(time=40.0, kind="departure", node_id=4),
    ]
    pool = NodePool.from_schedule(nodes, initial_active=5, events=events)

    # Before t=10 nothing fires.
    out = pool.tick(5.0)
    assert out == []
    # At t=12 we should observe the departure.
    out = pool.tick(12.0)
    assert len(out) == 1
    assert out[0].kind == "departure" and out[0].node_id == 2
    assert not pool.active_mask[2]
    # By t=50 we should observe the re-arrival of node 2 and the departure
    # of node 4 (in time order).
    out = pool.tick(50.0)
    kinds = [(e.time, e.kind, e.node_id) for e in out]
    assert kinds == [(25.0, "arrival", 2), (40.0, "departure", 4)]
    assert pool.active_mask[2] and not pool.active_mask[4]
