"""P9 -- churn-recovery experiment harness.

Runs the four ablation cells of the LSTM/ART grid (plus the static
baselines) under a *shared* scripted churn schedule per seed, then
computes per-departure Time-to-Recover (TTR) for each cell.

See ``docs/CHURN_RECOVERY_DESIGN.md`` for the experimental protocol.

Usage
-----

    python -m bench.recovery_sweep --seeds 5 --episode-secs 600 \
        --arrival-rate 1.0 --out runs/recovery_v1

Outputs under ``<out>/``::

    raw/
      seed42/
        events.csv          # the shared scripted churn schedule
        plain/ttr.csv       # one row per departure event
        lstm_only/ttr.csv
        art_only/ttr.csv
        lstm_art/ttr.csv
        round_robin/ttr.csv
        greedy_latency/ttr.csv
      seed43/...
    aggregated_ttr.csv      # per scheduler: median TTR + bootstrap 95% CI
    plots/
      ttr_box.png           # boxplot of TTR by scheduler
      ttr_recover_rate.png  # fraction of events recovered before episode end
      latency_trace_*.png   # per-seed latency trace overlays
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np

from baselines.drl_adapter import DRLScheduler
from baselines.greedy_latency import GreedyLatencyScheduler
from baselines.round_robin import RoundRobinScheduler
from bench.metrics import summarise, time_to_recover
from bench.simulator import RunResult, Simulator
from fog_head.node_pool import ChurnEvent, NodePool
from main import build_nodes
from utils.task import Task


# ---------------------------------------------------------------------------
# Workload / topology generators
# ---------------------------------------------------------------------------
def build_long_tasks(
    num_tasks: int, episode_secs: float, rng: random.Random
) -> List[Task]:
    """Tasks spread across the whole episode (Poisson-like arrivals).

    Existing ``main.build_tasks`` clusters arrivals in [0, 10s] which is
    fine for short steady-state runs but useless for measuring recovery
    after departures at e.g. t=200s. We instead generate uniformly-spaced
    arrivals jittered by a random offset and shuffled by id.
    """
    arrivals = sorted(rng.uniform(0.0, episode_secs) for _ in range(num_tasks))
    return [
        Task(
            task_id=i,
            critical=rng.choice([True, False]),
            size=rng.uniform(1e5, 1e7),
            cycles=rng.uniform(1e8, 1e10),
            arrival_time=arrivals[i],
        )
        for i in range(num_tasks)
    ]


def generate_churn_schedule(
    num_nodes: int,
    episode_secs: float,
    lambda_dep: float,
    lambda_arr: float,
    rng: random.Random,
) -> List[ChurnEvent]:
    """Pre-sample a Poisson event list for the whole episode.

    We use a thin-grid (per-second) Poisson sampler matching the
    NodePool's default behaviour so the event distribution is identical
    to a non-scripted run -- but the event *list* is fixed and shared
    across all schedulers in the cell.
    """
    events: List[ChurnEvent] = []
    active = set(range(num_nodes))
    inactive: set[int] = set()

    def _poisson(lam: float) -> int:
        if lam <= 0:
            return 0
        L = float(np.exp(-lam))
        k = 0
        p = 1.0
        while True:
            k += 1
            p *= rng.random()
            if p < L:
                return k - 1

    t = 0.0
    while t < episode_secs:
        t += 1.0
        for _ in range(_poisson(lambda_arr)):
            if not inactive:
                break
            idx = rng.choice(sorted(inactive))
            inactive.remove(idx)
            active.add(idx)
            events.append(ChurnEvent(time=t, kind="arrival", node_id=idx))
        for _ in range(_poisson(lambda_dep)):
            if len(active) <= 1:
                break
            idx = rng.choice(sorted(active))
            active.remove(idx)
            inactive.add(idx)
            events.append(ChurnEvent(time=t, kind="departure", node_id=idx))
    return events


# ---------------------------------------------------------------------------
# Scheduler factory
# ---------------------------------------------------------------------------
ABLATION_CELLS = [
    # (label, factory)
    (
        "plain",
        lambda d: DRLScheduler(
            run_dir=d, use_lstm=False, use_art=False, name="drl_plain"
        ),
    ),
    (
        "lstm_only",
        lambda d: DRLScheduler(
            run_dir=d, use_lstm=True, use_art=False, name="drl_lstm_only"
        ),
    ),
    (
        "art_only",
        lambda d: DRLScheduler(
            run_dir=d, use_lstm=False, use_art=True, name="drl_art_only"
        ),
    ),
    (
        "lstm_art",
        lambda d: DRLScheduler(
            run_dir=d, use_lstm=True, use_art=True, name="drl_lstm_art"
        ),
    ),
    ("round_robin", lambda d: RoundRobinScheduler()),
    ("greedy_latency", lambda d: GreedyLatencyScheduler()),
]


# Filled in by ``main()`` from CLI args before any per-seed call.
_TTR_PARAMS = {
    "baseline_window": 60.0,
    "recover_window": 30.0,
    "recover_step": 1.0,
    "tol": 0.20,
    "debounce": 2,
}


# ---------------------------------------------------------------------------
# Per-seed runner
# ---------------------------------------------------------------------------
def run_seed(
    seed: int,
    out_dir: str,
    num_nodes: int,
    initial_active: int,
    episode_secs: float,
    arrival_rate: float,
    lambda_dep: float,
    lambda_arr: float,
) -> Dict[str, Dict]:
    """Run all cells under one shared scripted churn schedule.

    Returns ``{cell_label: {"ttr": [...], "summary": {...}, "result": RunResult}}``.
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)

    # 1. Workload + churn schedule (same for every cell).
    num_tasks = int(arrival_rate * episode_secs)
    tasks = build_long_tasks(num_tasks, episode_secs, rng)
    nodes_template = build_nodes(num_nodes)
    schedule = generate_churn_schedule(
        num_nodes, episode_secs, lambda_dep, lambda_arr, rng
    )

    # Persist the schedule for replication.
    with open(os.path.join(out_dir, "events.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "kind", "node_id"])
        w.writeheader()
        for ev in schedule:
            w.writerow({"time": ev.time, "kind": ev.kind, "node_id": ev.node_id})

    # 2. Run each cell.
    out: Dict[str, Dict] = {}
    for label, factory in ABLATION_CELLS:
        cell_dir = os.path.join(out_dir, label)
        os.makedirs(cell_dir, exist_ok=True)

        # NodePool factory must produce a *fresh* pool per run because
        # ``Simulator.run`` calls ``tick`` which mutates state. Capture
        # the schedule via default-arg trick.
        def _pool(_sched=list(schedule), _na=initial_active, _nodes=nodes_template):
            return NodePool.from_schedule(_nodes, _na, _sched)

        sim = Simulator(nodes_template, pool_factory=_pool)
        scheduler = factory(cell_dir)
        result: RunResult = sim.run(scheduler, tasks, seed=seed)

        ttr_rows = time_to_recover(
            result,
            baseline_window=_TTR_PARAMS["baseline_window"],
            recover_window=_TTR_PARAMS["recover_window"],
            recover_step=_TTR_PARAMS["recover_step"],
            tol=_TTR_PARAMS["tol"],
            debounce=_TTR_PARAMS["debounce"],
        )
        with open(os.path.join(cell_dir, "ttr.csv"), "w", newline="") as f:
            if ttr_rows:
                w = csv.DictWriter(f, fieldnames=list(ttr_rows[0].keys()))
                w.writeheader()
                w.writerows(ttr_rows)

        summary = summarise(result, num_nodes=num_nodes)
        with open(os.path.join(cell_dir, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary.keys()))
            w.writeheader()
            w.writerow(summary)

        # Per-task latency trace for trace plots.
        with open(os.path.join(cell_dir, "trace.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arrival_time", "latency"])
            for r in result.records:
                w.writerow([r.arrival_time, r.completion_time - r.arrival_time])

        out[label] = {"ttr": ttr_rows, "summary": summary, "result": result}
        print(
            f"[recovery] seed={seed} cell={label:<14}  "
            f"latency_mean={summary['latency_mean']:.2f}  "
            f"events={len(ttr_rows)}  "
            f"recovered={sum(1 for r in ttr_rows if r['censored'] == 0)}/{len(ttr_rows)}"
        )
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _bootstrap_median_ci(
    values: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, rng=None
) -> Tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = rng or np.random.default_rng(0)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(values)
    for i in range(n_boot):
        sample = values[rng.integers(0, n, n)]
        boots[i] = float(np.median(sample))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.median(values)), float(lo), float(hi)


def aggregate(per_seed_results: Dict[int, Dict[str, Dict]]) -> List[dict]:
    """Aggregate TTR across (seed, event) pairs per cell."""
    by_cell: Dict[str, List[float]] = {}
    censored_by_cell: Dict[str, List[int]] = {}
    latency_by_cell: Dict[str, List[float]] = {}
    for seed, cells in per_seed_results.items():
        for label, payload in cells.items():
            for row in payload["ttr"]:
                by_cell.setdefault(label, [])
                censored_by_cell.setdefault(label, [])
                if row["censored"] == 0:
                    by_cell[label].append(row["ttr"])
                censored_by_cell[label].append(row["censored"])
            latency_by_cell.setdefault(label, []).append(
                payload["summary"]["latency_mean"]
            )

    rows: List[dict] = []
    for label in sorted(by_cell):
        vals = np.array(by_cell[label], dtype=np.float64)
        median, lo, hi = _bootstrap_median_ci(vals)
        n_total = len(censored_by_cell[label])
        n_recovered = sum(1 for c in censored_by_cell[label] if c == 0)
        rows.append(
            {
                "scheduler": label,
                "n_events": n_total,
                "n_recovered": n_recovered,
                "recover_rate": n_recovered / max(1, n_total),
                "ttr_median": median,
                "ttr_ci_low": lo,
                "ttr_ci_high": hi,
                "ttr_mean": float(vals.mean()) if len(vals) else float("nan"),
                "ttr_std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "latency_mean_mean": float(np.mean(latency_by_cell[label])),
                "latency_mean_std": (
                    float(np.std(latency_by_cell[label], ddof=1))
                    if len(latency_by_cell[label]) > 1
                    else 0.0
                ),
            }
        )
    return rows


def paired_wilcoxon(
    per_seed_results: Dict[int, Dict[str, Dict]], cell_a: str, cell_b: str
) -> Dict[str, float]:
    """Wilcoxon signed-rank on per-event TTR pairs (cell_a vs cell_b).

    Pairs events by (seed, event_index). Censored events are dropped
    from the test (right-censored TTRs are not exchangeable).
    """
    a_vals: List[float] = []
    b_vals: List[float] = []
    for seed, cells in per_seed_results.items():
        if cell_a not in cells or cell_b not in cells:
            continue
        ta = cells[cell_a]["ttr"]
        tb = cells[cell_b]["ttr"]
        for ra, rb in zip(ta, tb):
            if ra["censored"] == 0 and rb["censored"] == 0:
                a_vals.append(ra["ttr"])
                b_vals.append(rb["ttr"])
    if len(a_vals) < 5:
        return {
            "n_pairs": len(a_vals),
            "statistic": float("nan"),
            "pvalue": float("nan"),
        }
    try:
        from scipy.stats import wilcoxon

        stat, p = wilcoxon(a_vals, b_vals, alternative="less")
        return {
            "n_pairs": len(a_vals),
            "statistic": float(stat),
            "pvalue": float(p),
            "median_diff": float(np.median(np.array(a_vals) - np.array(b_vals))),
        }
    except ImportError:
        return {
            "n_pairs": len(a_vals),
            "statistic": float("nan"),
            "pvalue": float("nan"),
        }


def paired_latency_test(
    per_seed_results: Dict[int, Dict[str, Dict]], cell_a: str, cell_b: str
) -> Dict[str, float]:
    """Paired Wilcoxon on per-seed mean episode latency (cell_a < cell_b).

    Each seed produces one mean-latency sample for each cell, and the
    same scripted churn schedule drives both cells within a seed. This
    is the cleanest within-subject comparison available: the only
    difference is the scheduler, so any systematic latency gap is
    attributable to the scheduler.
    """
    a_vals: List[float] = []
    b_vals: List[float] = []
    for seed, cells in per_seed_results.items():
        if cell_a in cells and cell_b in cells:
            a_vals.append(cells[cell_a]["summary"]["latency_mean"])
            b_vals.append(cells[cell_b]["summary"]["latency_mean"])
    if len(a_vals) < 3:
        return {"n_pairs": len(a_vals), "pvalue": float("nan")}
    try:
        from scipy.stats import wilcoxon

        _, p = wilcoxon(a_vals, b_vals, alternative="less")
        return {
            "n_pairs": len(a_vals),
            "pvalue": float(p),
            "median_diff": float(np.median(np.array(a_vals) - np.array(b_vals))),
            "a_mean": float(np.mean(a_vals)),
            "b_mean": float(np.mean(b_vals)),
            "a_wins_seeds": int(np.sum(np.array(a_vals) < np.array(b_vals))),
        }
    except ImportError:
        return {"n_pairs": len(a_vals), "pvalue": float("nan")}


def paired_mcnemar(
    per_seed_results: Dict[int, Dict[str, Dict]], cell_a: str, cell_b: str
) -> Dict[str, float]:
    """McNemar-style exact binomial test on paired recovery outcomes.

    For each (seed, event_index) pair record whether each cell
    recovered. One-sided test: H_alt = A recovers more often than B on
    discordant pairs (a_wins > b_wins).
    """
    a_wins = b_wins = both = neither = 0
    for seed, cells in per_seed_results.items():
        if cell_a not in cells or cell_b not in cells:
            continue
        ta = cells[cell_a]["ttr"]
        tb = cells[cell_b]["ttr"]
        for ra, rb in zip(ta, tb):
            a_rec = ra["censored"] == 0
            b_rec = rb["censored"] == 0
            if a_rec and b_rec:
                both += 1
            elif a_rec and not b_rec:
                a_wins += 1
            elif b_rec and not a_rec:
                b_wins += 1
            else:
                neither += 1
    n_disc = a_wins + b_wins
    if n_disc == 0:
        return {
            "n_pairs": both + neither,
            "a_wins": a_wins,
            "b_wins": b_wins,
            "both_recovered": both,
            "neither_recovered": neither,
            "pvalue": float("nan"),
        }
    try:
        from scipy.stats import binomtest

        p = float(binomtest(a_wins, n_disc, p=0.5, alternative="greater").pvalue)
    except ImportError:
        p = float("nan")
    return {
        "n_pairs": both + neither + n_disc,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "both_recovered": both,
        "neither_recovered": neither,
        "pvalue": p,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _plot(per_seed_results, agg, out_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[recovery] matplotlib unavailable; skipping plots")
        return

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 1. TTR boxplot.
    cells = sorted(set(label for cells in per_seed_results.values() for label in cells))
    data = []
    labels = []
    for label in cells:
        vals = []
        for seed, c in per_seed_results.items():
            for row in c.get(label, {}).get("ttr", []):
                if row["censored"] == 0:
                    vals.append(row["ttr"])
        if vals:
            data.append(vals)
            labels.append(label)
    if data:
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(labels)), 5))
        ax.boxplot(data, tick_labels=labels)
        ax.set_ylabel("Time-to-Recover (s)")
        ax.set_title("TTR by scheduler (uncensored events only)")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "ttr_box.png"), dpi=120)
        plt.close(fig)

    # 2. Recovery-rate bar.
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(agg)), 4))
    xs = np.arange(len(agg))
    ax.bar(xs, [r["recover_rate"] for r in agg])
    ax.set_xticks(xs)
    ax.set_xticklabels([r["scheduler"] for r in agg], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of events recovered")
    ax.set_title("Recovery rate by scheduler")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "ttr_recover_rate.png"), dpi=120)
    plt.close(fig)

    # 3. Per-seed latency trace overlay (one figure per seed).
    for seed, cells in per_seed_results.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        for label, payload in cells.items():
            recs = payload["result"].records
            arrivals = np.array([r.arrival_time for r in recs])
            lats = np.array([r.completion_time - r.arrival_time for r in recs])
            order = np.argsort(arrivals)
            ax.plot(arrivals[order], _smooth(lats[order], 20), label=label, alpha=0.85)
        # Vertical lines for departure events.
        for ev in cells[next(iter(cells))]["result"].churn_events:
            if ev.kind == "departure":
                ax.axvline(ev.time, color="grey", alpha=0.3, linestyle="--")
        ax.set_xlabel("Arrival time (s)")
        ax.set_ylabel("Latency (smoothed, w=20)")
        ax.set_title(f"Latency trace -- seed {seed}")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, f"latency_trace_seed{seed}.png"), dpi=120)
        plt.close(fig)


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w:
        return x
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="same")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P9 churn-recovery sweep")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--num-nodes", type=int, default=10)
    p.add_argument("--initial-active", type=int, default=7)
    p.add_argument("--episode-secs", type=float, default=600.0)
    p.add_argument(
        "--arrival-rate", type=float, default=1.0, help="Tasks per simulated second"
    )
    p.add_argument("--lambda-dep", type=float, default=0.02)
    p.add_argument("--lambda-arr", type=float, default=0.01)
    p.add_argument("--out", type=str, default="runs/recovery")
    p.add_argument(
        "--ttr-tol",
        type=float,
        default=0.20,
        help="Recovery threshold: window mean <= L0*(1+tol).",
    )
    p.add_argument("--ttr-baseline-window", type=float, default=60.0)
    p.add_argument("--ttr-recover-window", type=float, default=30.0)
    p.add_argument("--ttr-debounce", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _TTR_PARAMS["baseline_window"] = args.ttr_baseline_window
    _TTR_PARAMS["recover_window"] = args.ttr_recover_window
    _TTR_PARAMS["tol"] = args.ttr_tol
    _TTR_PARAMS["debounce"] = args.ttr_debounce
    out = args.out
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)

    per_seed_results: Dict[int, Dict[str, Dict]] = {}
    for i in range(args.seeds):
        seed = args.seed_base + i
        seed_dir = os.path.join(raw, f"seed{seed}")
        per_seed_results[seed] = run_seed(
            seed=seed,
            out_dir=seed_dir,
            num_nodes=args.num_nodes,
            initial_active=args.initial_active,
            episode_secs=args.episode_secs,
            arrival_rate=args.arrival_rate,
            lambda_dep=args.lambda_dep,
            lambda_arr=args.lambda_arr,
        )

    agg = aggregate(per_seed_results)
    agg_csv = os.path.join(out, "aggregated_ttr.csv")
    if agg:
        with open(agg_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
            w.writeheader()
            w.writerows(agg)
    print(f"[recovery] wrote {agg_csv}")

    # Pre-registered hypothesis tests.
    tests_path = os.path.join(out, "hypothesis_tests.csv")
    pairs = [
        ("H1: lstm_art < plain", "lstm_art", "plain"),
        ("H2: lstm_art < lstm_only", "lstm_art", "lstm_only"),
        ("H3: lstm_art < art_only", "lstm_art", "art_only"),
    ]
    test_rows = []
    for name, a, b in pairs:
        # We test "a faster than b", i.e. TTR(a) < TTR(b), so feed (a, b)
        # to the one-sided ``less`` Wilcoxon.
        result = paired_wilcoxon(per_seed_results, a, b)
        result["hypothesis"] = name
        result["test"] = "wilcoxon_ttr_less"
        test_rows.append(result)
        # McNemar on recovery-outcome pairs; tests whether ``a`` recovers
        # more events than ``b``.
        mc = paired_mcnemar(per_seed_results, a, b)
        mc["hypothesis"] = name
        mc["test"] = "mcnemar_recover_rate_greater"
        test_rows.append(mc)
        # Paired Wilcoxon on per-seed mean episode latency -- the
        # strongest within-subject comparison.
        lat = paired_latency_test(per_seed_results, a, b)
        lat["hypothesis"] = name
        lat["test"] = "wilcoxon_latency_mean_less"
        test_rows.append(lat)
    if test_rows:
        # Union of keys so McNemar + Wilcoxon rows can coexist.
        all_keys: List[str] = []
        for r in test_rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with open(tests_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(test_rows)
    print(f"[recovery] wrote {tests_path}")

    _plot(per_seed_results, agg, out)
    print(f"[recovery] wrote plots to {os.path.join(out, 'plots')}")

    # Console summary.
    print(f"\n=== P9 churn-recovery results ({args.seeds} seeds) ===")
    cols = [
        "scheduler",
        "n_events",
        "recover_rate",
        "ttr_median",
        "ttr_ci_low",
        "ttr_ci_high",
        "latency_mean_mean",
    ]
    print("  ".join(f"{c:>20}" for c in cols))
    for r in agg:

        def fmt(v):
            if isinstance(v, float):
                return "nan" if v != v else f"{v:.3f}"
            return str(v)

        print("  ".join(f"{fmt(r.get(c, '')):>20}" for c in cols))

    print("\n=== Pre-registered hypothesis tests ===")
    for r in test_rows:
        test = r.get("test", "?")
        if test == "wilcoxon_ttr_less":
            print(
                f"  [Wilcoxon-TTR]   {r['hypothesis']:<32} "
                f"n={r.get('n_pairs', 0):>4}  "
                f"p={r.get('pvalue', float('nan')):.4f}  "
                f"median_diff={r.get('median_diff', float('nan')):.3f}"
            )
        elif test == "wilcoxon_latency_mean_less":
            print(
                f"  [Wilcoxon-Lat]   {r['hypothesis']:<32} "
                f"n={r.get('n_pairs', 0):>4}  "
                f"p={r.get('pvalue', float('nan')):.4f}  "
                f"a<b in {r.get('a_wins_seeds', 0)}/{r.get('n_pairs', 0)} seeds  "
                f"(means a={r.get('a_mean', 0):.1f}, b={r.get('b_mean', 0):.1f})"
            )
        else:
            print(
                f"  [McNemar    ]   {r['hypothesis']:<32} "
                f"a_wins={r.get('a_wins', 0):>3} / b_wins={r.get('b_wins', 0):>3}  "
                f"p={r.get('pvalue', float('nan')):.4f}"
            )


if __name__ == "__main__":
    main()
