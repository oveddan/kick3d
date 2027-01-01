# syntax=docker/dockerfile:1
# One image for the pipeline, the tests, the pose service and the key helper: they share one Python environment.
# It is filled by the same command as a Mac or a Linux machine, tools/setup/setup.py. No weights, no videos and no keys
# are in it: compose.yaml mounts the first two and passes the last at start. See docs/setup.md.
FROM ghcr.io/astral-sh/uv:0.13.15 AS uv

FROM node:24-bookworm-slim
# The list of trusted certificates, without which the key helper cannot reach Roboflow
RUN apt-get update && apt-get install --yes --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python
WORKDIR /kick3d

# The PyTorch to install: cpu, or gpu for an NVIDIA card
ARG TORCH=cpu

# The environment first, from the few files that decide it: a change of the code does not install it again
COPY tools/setup/setup.py tools/setup/parts.py tools/setup/
COPY pipeline/workflow/pyproject.toml pipeline/workflow/uv.lock pipeline/workflow/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv run --no-project --python 3.12 tools/setup/setup.py --no-weights --no-page --torch "$TORCH"

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv --mount=type=cache,target=/root/.npm \
    uv run --no-project --python 3.12 tools/setup/setup.py --no-weights --torch "$TORCH"

CMD ["pipeline/workflow/.venv/bin/python", "-B", "-m", "pytest", "tests", "-q", "-rs"]
