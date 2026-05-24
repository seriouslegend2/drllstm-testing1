"""P7 — multi-seed sweep harness.

Runs ``bench.compare`` for a grid of (seed, churn on/off) and aggregates
the per-run ``results.csv`` outputs into a single summary table plus
publication-ready plots with mean ± 95% CI error bars across seeds.

Usage::

    python -m bench.sweep --seeds 5 --out runs/sweep
    python -m bench.sweep --seeds 10 --num-tasks 600 --schedulers random,greedy_latency,drl

The output layout under ``<out>/`` is:

    <out>/
      raw/
        seed0_static/results.csv
        seed0_churn/results.csv
        seed1_static/results.csv
        ...
      aggregated.csv         # one row per (scheduler, regime), mean/std/ci across seeds
      plots/
        latency_mean.png     # bar chart with 95% CI error bars, static vs churn
        latency_p95.png
        jains_fairness.png
        deadline_miss_rate.png
        allocation_entropy.png
        makespan.png

Design invariants
-----------------
* Each seed is run under BOTH the static and churn regimes (if
  ``--regimes both``) so within-seed comparisons remain paired.
* The sub-process invocation reuses ``bench.compare`` end-to-end — the
  sweep script does not reimplement any of the scheduler or simulator
  glue, which keeps the single source of truth for the experimental
  protocol.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Sub-process runner
# ---------------------------------------------------------------------------
def _run_compare(
    seed: int,
    run_dir: str,
    num_tasks: int,
    num_nodes: int,
    schedulers: str,
    churn: bool,
    lambda_arr: float,
    lambda_dep: float,
) -> None:
    """Invoke ``bench.compare`` as a subprocess so we inherit its CLI contract.

    Runs inside the same Python interpreter (``sys.executable``) to pick up
    the local venv / Docker image environment.
    """
    cmd = [
        sys.executable,
        "-m",
        "bench.compare",
        "--seed",
        str(seed),
        "--num-tasks",
        str(num_tasks),
        "--num-nodes",
        str(num_nodes),
        "--run-dir",
        run_dir,
        "--schedulers",
        schedulers,
        "--no-plot",  # per-run plots are noise in a sweep
    ]
    if churn:
        cmd += [
            "--churn",
            "--lambda-arr",
            str(lambda_arr),
            "--lambda-dep",
            str(lambda_dep),
        ]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
_METRIC_KEYS = (
    "latency_mean",
    "latency_p95",
    "latency_p99",
    "makespan",
    "jains_fairness",
    "allocation_entropy",
    "deadline_miss_rate",
)


def _load_rows(csv_path: str) -> List[dict]:
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def _aggregate(
    per_seed: Dict[Tuple[int, str], List[dict]],
) -> List[dict]:
    """Aggregate per-seed rows into per (scheduler, regime) summary rows.

    ``per_seed`` maps ``(seed, regime)`` -> list of bench.compare rows
    (one per scheduler). We group by ``(scheduler, regime)`` across
    seeds and compute mean / std / 95% normal-approx CI.
    """
    grouped: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (_seed, regime), rows in per_seed.items():
        for row in rows:
            scheduler = row["scheduler"]
            for k in _METRIC_KEYS:
                try:
                    grouped[(scheduler, regime)][k].append(float(row[k]))
                except (KeyError, ValueError):
                    continue

    out: List[dict] = []
    for (scheduler, regime), metrics in grouped.items():
        agg_row = {"scheduler": scheduler, "regime": regime}
        for k, vals in metrics.items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            # 95% normal-approx CI half-width. For small N this is a
            # known approximation; the paper will note this and
            # optionally bootstrap in P8.
            ci = 1.96 * std / max(1.0, float(np.sqrt(len(arr))))
            agg_row[f"{k}_mean"] = mean
            agg_row[f"{k}_std"] = std
            agg_row[f"{k}_ci95"] = ci
            agg_row[f"{k}_n"] = len(arr)
        out.append(agg_row)
    # Stable sort so CSV output is diffable.
    out.sort(key=lambda r: (r["regime"], r["scheduler"]))
    return out


def _write_aggregated_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    # Union of keys across rows (different regimes may have different metrics).
    fieldnames: List[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Plots with CI error bars
# ---------------------------------------------------------------------------
def _plot_metric(
    rows: List[dict],
    metric: str,
    title: str,
    out_path: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    regimes = sorted({r["regime"] for r in rows})
    schedulers = sorted({r["scheduler"] for r in rows})

    means: Dict[str, Dict[str, float]] = {reg: {} for reg in regimes}
    cis: Dict[str, Dict[str, float]] = {reg: {} for reg in regimes}
    for r in rows:
        key_m = f"{metric}_mean"
        key_c = f"{metric}_ci95"
        if key_m not in r:
            continue
        means[r["regime"]][r["scheduler"]] = r[key_m]
        cis[r["regime"]][r["scheduler"]] = r.get(key_c, 0.0)

    x = np.arange(len(schedulers))
    width = 0.8 / max(1, len(regimes))

    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(schedulers)), 5))
    for i, reg in enumerate(regimes):
        vals = [means[reg].get(s, float("nan")) for s in schedulers]
        errs = [cis[reg].get(s, 0.0) for s in schedulers]
        ax.bar(x + i * width, vals, width, yerr=errs, capsize=3, label=reg)

    ax.set_xticks(x + width * (len(regimes) - 1) / 2)
    ax.set_xticklabels(schedulers, rotation=30, ha="right")
    ax.set_title(f"{title} (mean ± 95% CI across seeds)")
    ax.set_ylabel(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P7 multi-seed sweep harness")
    p.add_argument("--seeds", type=int, default=5, help="Number of seeds")
    p.add_argument("--seed-base", type=int, default=42, help="Base seed value")
    p.add_argument("--num-tasks", type=int, default=400)
    p.add_argument("--num-nodes", type=int, default=10)
    p.add_argument(
        "--schedulers",
        type=str,
        default="random,round_robin,greedy_latency,potential_game,genetic,drl",
    )
    p.add_argument(
        "--regimes",
        type=str,
        default="both",
        choices=["static", "churn", "both"],
        help="Which regime(s) to sweep over.",
    )
    p.add_argument("--lambda-arr", type=float, default=0.1)
    p.add_argument("--lambda-dep", type=float, default=0.1)
    p.add_argument("--out", type=str, default="runs/sweep")
    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep per-seed raw directories instead of cleaning up on error.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out
    raw_dir = os.path.join(out_dir, "raw")
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    regimes: List[str] = {
        "static": ["static"],
        "churn": ["churn"],
        "both": ["static", "churn"],
    }[args.regimes]

    per_seed: Dict[Tuple[int, str], List[dict]] = {}
    for i in range(args.seeds):
        seed = args.seed_base + i
        for regime in regimes:
            run_dir = os.path.join(raw_dir, f"seed{seed}_{regime}")
            os.makedirs(run_dir, exist_ok=True)
            print(f"[sweep] seed={seed} regime={regime} -> {run_dir}")
            _run_compare(
                seed=seed,
                run_dir=run_dir,
                num_tasks=args.num_tasks,
                num_nodes=args.num_nodes,
                schedulers=args.schedulers,
                churn=(regime == "churn"),
                lambda_arr=args.lambda_arr,
                lambda_dep=args.lambda_dep,
            )
            per_seed[(seed, regime)] = _load_rows(os.path.join(run_dir, "results.csv"))

    agg = _aggregate(per_seed)
    agg_csv = os.path.join(out_dir, "aggregated.csv")
    _write_aggregated_csv(agg_csv, agg)
    print(f"[sweep] wrote {agg_csv}")

    # Plots.
    for metric, title in [
        ("latency_mean", "Mean latency (s)"),
        ("latency_p95", "p95 latency (s)"),
        ("makespan", "Makespan (s)"),
        ("jains_fairness", "Jain's fairness"),
        ("allocation_entropy", "Allocation entropy"),
        ("deadline_miss_rate", "Deadline miss rate"),
    ]:
        _plot_metric(agg, metric, title, os.path.join(plots_dir, f"{metric}.png"))
    print(f"[sweep] wrote plots to {plots_dir}")

    # Human-readable summary.
    print(f"\n=== P7 aggregated sweep ({args.seeds} seeds, regimes: {regimes}) ===")
    cols = [
        "scheduler",
        "regime",
        "latency_mean_mean",
        "latency_mean_ci95",
        "jains_fairness_mean",
        "deadline_miss_rate_mean",
    ]
    print("  ".join(f"{c:>22}" for c in cols))
    for r in agg:

        def fmt(v):
            return f"{v:.4f}" if isinstance(v, float) else str(v)

        print("  ".join(f"{fmt(r.get(c, '')):>22}" for c in cols))

    if not args.keep_raw:
        # Leave raw data in place by default -- it's small and useful for
        # the paper's supplementary. Flag kept for future cleanup.
        pass


if __name__ == "__main__":
    main()
