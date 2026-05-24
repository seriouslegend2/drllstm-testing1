"""Scheduler-comparison metrics.

All functions take a ``RunResult`` (see ``bench.simulator``) and return
dicts or scalars suitable for a ``pandas.DataFrame`` row.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np

from bench.simulator import RunResult


def jains_fairness(counts: list[int]) -> float:
    """Jain's fairness index. 1.0 = perfectly balanced, 1/N = all on one node."""
    arr = np.asarray(counts, dtype=np.float64)
    s = float(arr.sum())
    if s == 0:
        return 0.0
    return float((s * s) / (len(arr) * np.sum(arr * arr)))


def allocation_entropy(counts: list[int]) -> float:
    """Normalised Shannon entropy in [0, 1]."""
    arr = np.asarray(counts, dtype=np.float64)
    s = float(arr.sum())
    if s == 0 or len(arr) <= 1:
        return 0.0
    p = arr / s
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(arr)))


def summarise(result: RunResult, num_nodes: int) -> Dict[str, float]:
    """Compute one row of benchmark metrics for a scheduler run."""
    latencies = np.array(
        [r.completion_time - r.arrival_time for r in result.records], dtype=np.float64
    )
    waits = np.array([r.wait_time for r in result.records], dtype=np.float64)
    services = np.array([r.service_time for r in result.records], dtype=np.float64)

    counter = Counter(result.assignments)
    counts = [counter.get(i, 0) for i in range(num_nodes)]

    makespan = (
        float(max(r.completion_time for r in result.records))
        - float(min(r.arrival_time for r in result.records))
        if result.records
        else 0.0
    )

    return {
        "scheduler": result.scheduler,
        "num_tasks": len(result.records),
        "latency_mean": float(latencies.mean()) if len(latencies) else 0.0,
        "latency_p50": float(np.percentile(latencies, 50)) if len(latencies) else 0.0,
        "latency_p95": float(np.percentile(latencies, 95)) if len(latencies) else 0.0,
        "latency_p99": float(np.percentile(latencies, 99)) if len(latencies) else 0.0,
        "wait_mean": float(waits.mean()) if len(waits) else 0.0,
        "service_mean": float(services.mean()) if len(services) else 0.0,
        "makespan": makespan,
        "jains_fairness": jains_fairness(counts),
        "allocation_entropy": allocation_entropy(counts),
        "deadline_miss_rate": (
            float(
                sum(1 for r in result.records if r.missed_deadline)
                / len(result.records)
            )
            if result.records
            else 0.0
        ),
        "max_node_count": max(counts) if counts else 0,
        "min_node_count": min(counts) if counts else 0,
    }


# ----------------------------------------------------------------------
# P9: Time-to-Recover metric for the churn-recovery experiment
# ----------------------------------------------------------------------
def _window_means(
    times: np.ndarray,
    values: np.ndarray,
    start: float,
    end: float,
    width: float,
    step: float,
) -> List[tuple[float, float]]:
    """Sliding-window means over ``(times, values)`` from ``start`` to ``end``.

    Returns list of ``(window_end_time, mean_within_window)`` tuples.
    Empty windows are skipped (NaN is not emitted).
    """
    out: list[tuple[float, float]] = []
    t = start + width
    while t <= end + 1e-9:
        mask = (times > t - width) & (times <= t)
        if mask.any():
            out.append((float(t), float(values[mask].mean())))
        t += step
    return out


def time_to_recover(
    result: RunResult,
    baseline_window: float = 60.0,
    recover_window: float = 30.0,
    recover_step: float = 5.0,
    tol: float = 0.10,
    debounce: int = 2,
) -> List[Dict[str, float]]:
    """Per-departure-event Time-to-Recover (TTR).

    For every departure ``ChurnEvent`` in ``result.churn_events``:

    1. ``L0``: mean per-task latency over the ``baseline_window`` seconds
       of *task arrivals* immediately preceding the event.
    2. Slide a ``recover_window`` window (step=``recover_step``) over
       arrivals after the event. Find the first window whose mean is
       <= ``L0 * (1 + tol)`` for ``debounce`` consecutive windows.
    3. ``ttr`` = (window_end_time - event.time). If never recovered,
       ``ttr = NaN`` and ``censored = 1``.

    Returns one dict per departure event with keys ``event_time``,
    ``baseline_latency``, ``ttr``, ``censored``, ``migrated_tasks``.

    Notes
    -----
    * Latency is measured per task as ``completion_time - arrival_time``;
      we anchor windows on ``arrival_time`` so the metric reflects when
      the system *started accepting* tasks at recovered latency, not when
      they finished. This avoids end-of-run truncation bias.
    * Events without a baseline (departure too close to t=0) are skipped.
    * The metric is robust to multiple events: each is scored
      independently against its own pre-event baseline.
    """
    if not result.records or not result.churn_events:
        return []

    arrivals = np.array([r.arrival_time for r in result.records], dtype=np.float64)
    latencies = np.array(
        [r.completion_time - r.arrival_time for r in result.records],
        dtype=np.float64,
    )
    order = np.argsort(arrivals)
    arrivals = arrivals[order]
    latencies = latencies[order]
    episode_end = float(max(arrivals[-1], result.records[-1].completion_time))

    out: list[Dict[str, float]] = []
    for ev in result.churn_events:
        if getattr(ev, "kind", None) != "departure":
            continue
        t_d = float(ev.time)
        if t_d < baseline_window:
            continue  # not enough history for a stable baseline
        pre_mask = (arrivals >= t_d - baseline_window) & (arrivals < t_d)
        if pre_mask.sum() < 5:
            continue
        L0 = float(latencies[pre_mask].mean())
        threshold = L0 * (1.0 + tol)

        windows = _window_means(
            arrivals, latencies, t_d, episode_end, recover_window, recover_step
        )
        ttr = float("nan")
        censored = 1
        consec = 0
        for t_w, mean_lat in windows:
            if mean_lat <= threshold:
                consec += 1
                if consec >= debounce:
                    ttr = t_w - t_d
                    censored = 0
                    break
            else:
                consec = 0

        out.append(
            {
                "event_time": t_d,
                "baseline_latency": L0,
                "threshold": threshold,
                "ttr": ttr,
                "censored": censored,
                "migrated_tasks": int(getattr(ev, "migrated_tasks", 0)),
            }
        )
    return out
