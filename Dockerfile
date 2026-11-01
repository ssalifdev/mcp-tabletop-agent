# Two images from one file:
#   docker build --target sim   -t tabletop-sim   .   # MuJoCo + MCP skill server ("edge")
#   docker build --target agent -t tabletop-agent .   # FastAPI agent service ("cloud")

FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN useradd --create-home --uid 10001 tabletop
COPY pyproject.toml README.md ./
COPY src ./src

# ------------------------------------------------------------------ sim / skills
FROM base AS sim
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install ".[mujoco]"
COPY scripts ./scripts
RUN python scripts/fetch_assets.py && chown -R tabletop /app/assets
ENV TABLETOP_BACKEND=mujoco \
    TABLETOP_ASSETS=/app/assets/franka_emika_panda/panda.xml \
    TABLETOP_HOST=0.0.0.0 \
    TABLETOP_PORT=8765
USER tabletop
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD python -c "import socket; socket.create_connection(('127.0.0.1', 8765), 2)"
CMD ["tabletop-skills-mcp", "--http"]

# ------------------------------------------------------------------ agent service
FROM base AS agent
RUN pip install .
ENV TABLETOP_HOST=0.0.0.0 TABLETOP_PORT=8000
USER tabletop
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["tabletop-service"]
