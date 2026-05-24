# DRL-LSTM-ART Fog Scheduler

Reinforcement-learning task scheduler for fog-computing clusters. Combines an
**LSTM encoder**, a **Fuzzy Adaptive Resonance Theory (ART)** regime detector,
**per-prototype stratified replay**, and a **Dueling Double DQN** head.
Shipped with a discrete-event simulator, a panel of baseline schedulers, a
multi-seed sweep harness, and a Docker-based reproducibility setup.

> Honors project — IIIT Sri City. Supervisor: Dr. Sreeja S.R.
> Builds on *"Improving DRL-LSTM for Balanced Fog Computing Task Allocation"*
> (full PDF in repo root).

---

## Highlights

- **LSTM + Fuzzy ART + Dueling DDQN** agent (`fog_head/`) with novelty-based
  intrinsic reward and ε-greedy + Boltzmann exploration.
- **Discrete-event simulator** (`bench/simulator.py`) with optional Poisson
  node-churn (join/leave) and a task-migration model.
- **Six baseline schedulers** for apples-to-apples comparison: random,
  round-robin, greedy-latency, potential-game, genetic, and DRL
  (`baselines/`).
- **Multi-seed sweep harness** that aggregates mean ± 95 % CI across seeds
  and emits publication-ready plots (`bench/sweep.py`).
- **2 × 2 LSTM × ART ablation** to isolate the contribution of each
  architectural component.
- **Deterministic Docker image** for byte-identical reproductions
  (`deploy/`).

---

## Repository layout

```
drllstm-testing1/
├── main.py                 # Entry point — drives FogHead over a synthetic workload
├── config.py               # Physical constants (bandwidth, CPU, noise, ...)
├── fog_head/               # Central scheduler
│   ├── fog_head.py         #   Orchestrates per-task decision
│   ├── lstm_drl_agent.py   #   LSTM + Dueling-DQN agent (the core)
│   ├── art_layer.py        #   Fuzzy Adaptive Resonance Theory layer
│   ├── node_pool.py        #   Active-mask + churn-aware node bookkeeping
│   └── coordinator.py
├── fog_node/               # Per-node queues + task processor
├── models/                 # Analytical models (delay, reliability, workload, priority)
├── baselines/              # Baseline schedulers (random, RR, greedy, GA, PG, DRL adapter)
├── bench/                  # Simulator, metrics, compare, sweep, recovery_sweep
├── deploy/                 # Dockerfile, docker-compose, reproducibility README
├── docs/                   # Design docs, paper draft, comparison reports, PPTX
├── tests/                  # pytest suite (agent state, ART, baselines, simulator, ...)
├── utils/                  # Logger, Task dataclass
├── images/                 # Saved training-curve / Q-value / allocation plots
└── runs/                   # Per-run output dirs (gitignored)
```

---

## Quickstart

### Local

```bash
# 1. Install deps (Python 3.10+)
pip install -r requirements.txt

# 2. Run the default synthetic workload (4990 tasks, 10 nodes, seed 42)
python main.py --seed 42 --num-tasks 500 --num-nodes 10 -v

# 3. Compare DRL against all baselines on the same task stream
python -m bench.compare \
    --seed 42 --num-tasks 400 --num-nodes 10 \
    --schedulers random,round_robin,greedy_latency,potential_game,genetic,drl

# 4. Multi-seed sweep with 95% CI error bars
python -m bench.sweep --seeds 5 --out runs/sweep
```

Outputs land under `runs/<timestamp>/`:
`q_values.csv`, `task_allocation.csv`, `losses.csv`, `rewards.csv`,
`run.log`, and (for `bench.*`) `results.csv` + comparison plots.

### Docker (recommended for reproductions)

```bash
docker build -t drllstm-fog:repro -f deploy/Dockerfile .
docker run --rm -v "$(pwd)/runs:/app/runs" drllstm-fog:repro
```

See [`deploy/README.md`](deploy/README.md) for the churn benchmark, sweep,
and determinism guarantees.

---

## CLI reference (selected)

`python main.py`

| Flag           | Default | Meaning                                          |
|----------------|---------|--------------------------------------------------|
| `--seed`       | 42      | Global RNG seed (`random`, NumPy, PyTorch)       |
| `--num-tasks`  | 4990    | Number of synthetic tasks to schedule            |
| `--num-nodes`  | 10      | Topology size (cycled from default templates)    |
| `--run-dir`    | auto    | Output dir; defaults to `runs/<timestamp>/`      |
| `-v/--verbose` | off     | INFO-level logging (default is WARNING)          |

`python -m bench.compare` and `python -m bench.sweep` accept the same seed /
topology flags plus `--schedulers`, `--churn`, `--lambda-arr`, `--lambda-dep`.

---

## Architecture in one diagram

```
            ┌────────────────────────────────────────────────┐
 task ─────▶│ FogHead.process_task                           │
            │   state = (delay, reliability, workload) × N   │
            │   ┌────────────────────────────────────────┐   │
            │   │ DRLAgent.schedule_task                 │   │
            │   │   ├─ enhance state (alloc + trend + t) │   │
            │   │   ├─ LSTM encoder ──▶ h_t              │   │
            │   │   ├─ Fuzzy ART(h_t) ──▶ prototype, ν   │   │
            │   │   ├─ Dueling head: Q = V + (A − mean A)│   │
            │   │   ├─ ε-greedy / Boltzmann selection    │   │
            │   │   ├─ reward = perf + balance + ν       │   │
            │   │   └─ stratified replay → train()       │   │
            │   └────────────────────────────────────────┘   │
            └────────────────────────────────────────────────┘
                            │ assigned node
                            ▼
                      ┌────────────┐
                      │  FogNode   │  per-node queues + processor
                      └────────────┘
```

Per-prototype replay buckets resist catastrophic forgetting under node
churn; the novelty term encourages exploration of newly emerged regimes.

---

## Tests

```bash
pytest -q
```

Covers agent state encoding, ART matching, baseline correctness, the
discrete-event simulator, churn-recovery metrics, and the node pool.

---

## Documentation

- [`docs/PAPER_DRAFT.md`](docs/PAPER_DRAFT.md) — full paper draft.
- [`docs/P4_DESIGN.md`](docs/P4_DESIGN.md) — LSTM + ART + Dueling design.
- [`docs/CHURN_RECOVERY_DESIGN.md`](docs/CHURN_RECOVERY_DESIGN.md) — churn
  experiment protocol and the 2 × 2 ablation.
- [`docs/COMPARISON_OLD_VS_NEW.md`](docs/COMPARISON_OLD_VS_NEW.md) — what
  changed vs. the original deck baseline.
- [`IMPLEMENTATION_AUDIT.md`](IMPLEMENTATION_AUDIT.md) — pre-rework audit.
- [`RESEARCH_AND_NEXT_STEPS.md`](RESEARCH_AND_NEXT_STEPS.md) — research
  synthesis and roadmap.

---

## Citation

If you use this code, please cite the paper draft above. A formal BibTeX
entry will be added on publication.

## License

Research code, no license file yet — contact the author before
redistribution.
