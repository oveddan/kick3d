# syntax=docker/dockerfile:1
# One image for the pipeline, the tests, the pose service and the key helper: they share one Python environment.
# It is filled by the same command as a Mac or a Linux machine, tools/setup/setup.py. No weights, no videos and no keys
# are in it: compose.yaml mounts the first two and passes the last at start. See docs/setup.md. What enters: .dockerignore.
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

FROM node:24-bookworm-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202
# The list of trusted certificates, without which the key helper cannot reach Roboflow
RUN apt-get update && apt-get install --yes --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python
# Nothing below runs as root: node is user 1000 of the base image
RUN mkdir /kick3d /opt/python && chown node:node /kick3d /opt/python
USER node
WORKDIR /kick3d

# The PyTorch to install: cpu, or gpu for an NVIDIA card
ARG TORCH=cpu

# The environment first, from the few files that decide it: a change of the code does not install it again
COPY --chown=node:node tools/setup/setup.py tools/setup/parts.py tools/setup/
COPY --chown=node:node pipeline/workflow/pyproject.toml pipeline/workflow/uv.lock pipeline/workflow/
RUN --mount=type=cache,target=/cache/uv,uid=1000,gid=1000 \
    UV_CACHE_DIR=/cache/uv uv run --no-project --python 3.12 tools/setup/setup.py --no-weights --no-page --torch "$TORCH"

COPY --chown=node:node . .
RUN --mount=type=cache,target=/cache/uv,uid=1000,gid=1000 --mount=type=cache,target=/cache/npm,uid=1000,gid=1000 \
    UV_CACHE_DIR=/cache/uv npm_config_cache=/cache/npm uv run --no-project --python 3.12 tools/setup/setup.py --no-weights --torch "$TORCH"

CMD ["pipeline/workflow/.venv/bin/python", "-B", "-m", "pytest", "tests", "-q", "-rs"]
