# P5 — Reproducibility harness

Minimal Docker-based harness for the DRL-LSTM-ART fog scheduler.
Hardware-free by design: the user descoped Raspberry Pi / FogBus2
deployment, so this directory only contains what's needed to get
byte-identical benchmark numbers on someone else's machine.

## Files

- `Dockerfile` — Python 3.12-slim base, CPU-only PyTorch wheel,
  deterministic env vars (`PYTHONHASHSEED=0`, `MPLBACKEND=Agg`), runs
  the unit-test suite at build time.
- `docker-compose.yml` — thin wrapper exposing two services:
  - `bench` runs the default benchmark.
  - `test` runs `pytest -q`.

## Usage

Build once:

```
docker build -t drllstm-fog:repro -f deploy/Dockerfile .
```

Run the default benchmark (400 tasks × 10 nodes, seed 42,
all schedulers). Results land in `./runs/docker_default/` on the host:

```
docker run --rm -v "$(pwd)/runs:/app/runs" drllstm-fog:repro
```

Run a churn benchmark:

```
docker run --rm -v "$(pwd)/runs:/app/runs" drllstm-fog:repro \
    python -m bench.compare \
        --num-tasks 400 --num-nodes 10 --seed 42 \
        --schedulers random,round_robin,greedy_latency,drl \
        --churn --lambda-arr 0.1 --lambda-dep 0.1 \
        --run-dir /app/runs/docker_churn
```

Run the multi-seed sweep (P7, 5 seeds × all schedulers):

```
docker run --rm -v "$(pwd)/runs:/app/runs" drllstm-fog:repro \
    python -m bench.sweep --seeds 5 --out /app/runs/sweep
```

Run the tests:

```
docker compose -f deploy/docker-compose.yml run --rm test
```

## Determinism guarantees

The harness fixes:

- `PYTHONHASHSEED=0` (dict/set ordering).
- `random`, `numpy.random`, `torch.manual_seed` all seeded from the `--seed` CLI
  flag inside `main.py` / `bench.compare` (P0).
- `matplotlib` uses the non-interactive `Agg` backend — no X server required.

What we *do not* guarantee:

- Bit-identical results between CPU and GPU (different BLAS kernels).
- Bit-identical results across PyTorch versions.

The Dockerfile pins `python:3.12-slim` + the PyTorch CPU wheel so the
two guarantees above hold for anyone running the published image.
