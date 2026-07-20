# KadalonAI production image.
# Multi-stage build: a slim runtime image with the package and its serving deps.

# ---- Build stage ----
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Install build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

# Install runtime + serving extras
RUN pip install --upgrade pip \
    && pip install ".[serving]"

# ---- Runtime stage ----
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    LOG_LEVEL=INFO \
    MODEL_PATH=outputs/models/best.pt

WORKDIR /app

# OpenCV needs libgl at runtime; copy from builder.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash kadalonai

# Copy installed packages from the builder stage
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /build/src /app/src
COPY --from=builder /build/scripts /app/scripts
COPY --from=builder /build/configs /app/configs
COPY --from=builder /build/pyproject.toml /app/
COPY --from=builder /build/README.md /app/

# Pre-create outputs directory structure with correct perms
RUN mkdir -p /app/outputs/{models,results,logs} \
    && chown -R kadalonai:kadalonai /app

USER kadalonai
EXPOSE 8000

# Healthcheck against /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Default: launch uvicorn with the FastAPI app
CMD ["python", "-m", "uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
