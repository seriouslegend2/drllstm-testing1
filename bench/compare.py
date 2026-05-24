"""P1 scheduler-comparison harness.

Example::

    python -m bench.compare --seed 42 --num-tasks 500 --num-nodes 10 \
        --schedulers random,round_robin,greedy_latency,potential_game,genetic,drl

This command generates a *single* task stream from ``--seed``, clones the
node topology for each scheduler, runs every scheduler through
``bench.simulator.Simulator``, writes one row of metrics per scheduler to
``<run-dir>/results.csv``, and saves a summary bar plot to
``<run-dir>/comparison.png``.

Design invariants
-----------------
* All schedulers see the *same* tasks (byte-identical, same order).
* Each scheduler starts with a freshly deep-copied node topology (no state
  bleed between runs).
* Each scheduler gets a deterministic seed derived from ``--seed`` so its
  internal RNG is reproducible *and* independent of sibling runs.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from datetime import datetime
from typing import List

import numpy as np

from baselines.base import Scheduler
from baselines.genetic import GeneticScheduler
from baselines.greedy_latency import GreedyLatencyScheduler
from baselines.potential_game import PotentialGameScheduler
from baselines.random_sched import RandomScheduler
from baselines.round_robin import RoundRobinScheduler
from bench.metrics import summarise
from bench.simulator import Simulator
from fog_head.node_pool import NodePool
from main import _DEFAULT_NODE_TEMPLATES, build_nodes, build_tasks, set_global_seed
from utils.logger import configure, log


_BASELINE_FACTORIES = {
    "random": lambda _rd: RandomScheduler(),
    "round_robin": lambda _rd: RoundRobinScheduler(),
    "greedy_latency": lambda _rd: GreedyLatencyScheduler(),
    "potential_game": lambda _rd: PotentialGameScheduler(),
    "genetic": lambda _rd: GeneticScheduler(),
    # drl is handled separately to avoid importing torch unless requested.
}


def _build_scheduler(name: str, run_dir: str) -> Scheduler:
    if name == "drl":
        from baselines.drl_adapter import DRLScheduler  # lazy: torch

        drl_run_dir = os.path.join(run_dir, "drl")
        os.makedirs(drl_run_dir, exist_ok=True)
        return DRLScheduler(run_dir=drl_run_dir)
    if name in _BASELINE_FACTORIES:
        return _BASELINE_FACTORIES[name](run_dir)
    raise KeyError(f"Unknown scheduler: {name!r}")


def _make_run_dir(explicit: str | None) -> str:
    if explicit:
        os.makedirs(explicit, exist_ok=True)
        return explicit
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join("runs", f"bench_{stamp}")
    os.makedirs(path, exist_ok=True)
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P1 scheduler benchmark")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-tasks", type=int, default=500)
    p.add_argument("--num-nodes", type=int, default=10)
    p.add_argument("--run-dir", type=str, default=None)
    p.add_argument(
        "--schedulers",
        type=str,
        default="random,round_robin,greedy_latency,potential_game,genetic",
        help="Comma-separated scheduler names. Append 'drl' to include the DRL agent.",
    )
    p.add_argument("--no-plot", action="store_true", help="Skip comparison plot")
    p.add_argument("-v", "--verbose", action="store_true")
    # P3 churn.
    p.add_argument(
        "--churn",
        action="store_true",
        help="Enable dynamic node arrival/departure (NodePool)",
    )
    p.add_argument(
        "--lambda-arr",
        type=float,
        default=0.05,
        help="Poisson rate (events/s) of node arrivals",
    )
    p.add_argument(
        "--lambda-dep",
        type=float,
        default=0.05,
        help="Poisson rate (events/s) of node departures",
    )
    p.add_argument(
        "--initial-active",
        type=int,
        default=None,
        help="Active nodes at t=0 (defaults to num-nodes)",
    )
    return p.parse_args()


def _write_results_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_comparison(rows: List[dict], png_path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not available; skipping plot")
        return

    names = [r["scheduler"] for r in rows]
    metrics = [
        ("latency_mean", "Mean latency (s)"),
        ("latency_p95", "p95 latency (s)"),
        ("makespan", "Makespan (s)"),
        ("jains_fairness", "Jain's fairness (1=best)"),
        ("allocation_entropy", "Allocation entropy (1=best)"),
        ("deadline_miss_rate", "Deadline miss rate"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title) in zip(axes.flat, metrics):
        values = [r[key] for r in rows]
        ax.bar(names, values)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    run_dir = _make_run_dir(args.run_dir)
    configure(
        level="INFO" if args.verbose else "WARNING",
        log_file=os.path.join(run_dir, "bench.log"),
    )
    log(f"Run dir: {run_dir}")
    log(f"Args: {vars(args)}")

    # Master seed drives task generation.
    set_global_seed(args.seed)
    task_rng = random.Random(args.seed)
    tasks = build_tasks(args.num_tasks, task_rng)
    nodes_template = build_nodes(args.num_nodes)

    # P3: optional dynamic churn. Each scheduler gets its own freshly-seeded
    # NodePool so arrival / departure events are identical across schedulers.
    if args.churn:
        initial = args.initial_active or args.num_nodes
        initial = max(1, min(initial, args.num_nodes))

        def pool_factory(
            lam_arr=args.lambda_arr,
            lam_dep=args.lambda_dep,
            init=initial,
            seed=args.seed,
        ):
            return NodePool(
                templates=nodes_template,
                initial_active=init,
                lambda_arr=lam_arr,
                lambda_dep=lam_dep,
                rng=random.Random(seed ^ 0xC0DE),
            )
    else:
        pool_factory = None

    simulator = Simulator(nodes_template, pool_factory=pool_factory)
    scheduler_names = [n.strip() for n in args.schedulers.split(",") if n.strip()]

    rows: List[dict] = []
    for i, name in enumerate(scheduler_names):
        log(f"[{i + 1}/{len(scheduler_names)}] running {name}")
        sched = _build_scheduler(name, run_dir)
        # Per-scheduler sub-seed: deterministic, non-colliding.
        sub_seed = (args.seed * 1000003 + i) & 0x7FFFFFFF
        result = simulator.run(sched, tasks, seed=sub_seed)
        row = summarise(result, num_nodes=args.num_nodes)
        rows.append(row)

    csv_path = os.path.join(run_dir, "results.csv")
    _write_results_csv(csv_path, rows)
    log(f"Wrote {csv_path}")

    if not args.no_plot:
        png_path = os.path.join(run_dir, "comparison.png")
        _plot_comparison(rows, png_path)
        log(f"Wrote {png_path}")

    # Human-readable summary to stdout.
    print(f"\n=== P1 Benchmark results ({run_dir}) ===")
    header = [
        "scheduler",
        "latency_mean",
        "latency_p95",
        "makespan",
        "jains_fairness",
        "allocation_entropy",
        "deadline_miss_rate",
    ]
    print("  ".join(f"{h:>18}" for h in header))
    for r in rows:
        print(
            "  ".join(
                f"{r[h]:>18.4f}" if isinstance(r[h], float) else f"{r[h]:>18}"
                for h in header
            )
        )


if __name__ == "__main__":
    main()
