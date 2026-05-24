# Minimal reproducibility image for the DRL-LSTM-ART fog scheduler.
#
# Goal of this harness (P5): a single `docker build` + `docker run` invocation
# that reproduces the benchmark numbers we report in the paper, without any
# Raspberry Pi / FogBus2 hardware dependency. Simulation only, matching the
# user's simulation-only scope for this honors project.
#
# Use:
#   docker build -t drllstm-fog:repro -f deploy/Dockerfile .
#   docker run --rm -v $(pwd)/runs:/app/runs drllstm-fog:repro
#
# The default CMD runs the multi-seed sweep (P7) and writes results into
# /app/runs which is bind-mounted back to the host.

FROM python:3.12-slim

# System packages required by matplotlib's Agg backend (headless plotting).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libfreetype6-dev \
        libpng-dev \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so the image layer caches independently of source.
COPY requirements.txt /app/requirements.txt
# CPU-only torch wheel keeps the image small; override with build-arg if GPU needed.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy source last so code edits don't bust the dependency cache layer.
COPY . /app

# Determinism: fix hash seed so Python set/dict ordering is reproducible.
ENV PYTHONHASHSEED=0
ENV PYTHONDONTWRITEBYTECODE=1
ENV MPLBACKEND=Agg

# Sanity-check the test suite at build time; cheap and guards against broken images.
RUN python -m pytest -q

# Default: run a small benchmark sweep. Override at `docker run ...` time.
CMD ["python", "-m", "bench.compare", \
     "--num-tasks", "400", \
     "--num-nodes", "10", \
     "--seed", "42", \
     "--schedulers", "random,round_robin,greedy_latency,genetic,potential_game,drl", \
     "--run-dir", "/app/runs/docker_default"]
