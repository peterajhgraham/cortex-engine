# syntax=docker/dockerfile:1.7
# CUDA serving image. No CUDA base image is needed: the PyPI torch wheel ships
# the CUDA user-space libraries (nvidia-* wheels) and the NVIDIA container
# toolkit injects the host driver. Nothing is compiled, so no -devel stage.

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
# Dependencies first, resolved from pyproject.toml against a stub package, so a
# source change rebuilds only the last layer, not torch. constraints.txt pins
# the tested versions.
COPY pyproject.toml README.md LICENSE constraints.txt ./
RUN mkdir cortex && touch cortex/__init__.py \
    && pip install -c constraints.txt . \
    && pip uninstall -y cortex-engine

COPY cortex ./cortex
RUN pip install --no-deps .

FROM python:3.12-slim AS runtime

# The nvidia/cuda images set these; the container toolkit reads them to decide
# which GPUs and driver libraries to inject.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

RUN groupadd -r cortex && useradd -r -g cortex cortex
USER cortex

EXPOSE 8080

# /ready, not /health: it turns true only after warmup has run the model.
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/ready', timeout=2)" || exit 1

CMD ["uvicorn", "cortex.serve.app:app", "--host", "0.0.0.0", "--port", "8080"]
